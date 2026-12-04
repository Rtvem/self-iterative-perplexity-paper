"""Compute-Optimal Self-Iteration package (Paper IV)."""

from __future__ import annotations

import importlib.util

from .compute_optimal_theory import (
    bang_per_flop_index,
    break_even_queries_small_vs_large,
    bridge_e2e_validity,
    compositional_bridge_compute,
    compute_potential_phi,
    contrastive_pair_variance_exact,
    extinction_threshold_ei,
    extinction_threshold_grpo,
    lifecycle_critical_queries,
    mixture_anchor_kl_bound,
    optimal_bridge_chunk_noisy,
    optimal_bridge_chunk_sound,
    optimal_lifecycle_target_p,
    pass_at_k,
    pass_at_k_inversion_curve,
    polynomial_bridge_eps_threshold,
    simulate_stop_on_signal_bias_and_variance,
    simulate_support_extinction,
    stop_on_signal_expected_rollouts,
    stopped_rloo_bias_factor,
    total_lifecycle_cost,
)

__all__ = [
    "extinction_threshold_ei",
    "extinction_threshold_grpo",
    "pass_at_k",
    "pass_at_k_inversion_curve",
    "mixture_anchor_kl_bound",
    "simulate_support_extinction",
    "stop_on_signal_expected_rollouts",
    "stopped_rloo_bias_factor",
    "contrastive_pair_variance_exact",
    "bang_per_flop_index",
    "compute_potential_phi",
    "simulate_stop_on_signal_bias_and_variance",
    "optimal_bridge_chunk_sound",
    "bridge_e2e_validity",
    "compositional_bridge_compute",
    "optimal_bridge_chunk_noisy",
    "polynomial_bridge_eps_threshold",
    "lifecycle_critical_queries",
    "optimal_lifecycle_target_p",
    "total_lifecycle_cost",
    "break_even_queries_small_vs_large",
]

if importlib.util.find_spec(".costar_si_engine", __name__) is not None:
    from .costar_si_engine import (
        COSTARSIController,
        CompositionalLoRAPolicy,
        run_costar_si_lifecycle_benchmark,
        verify_policy_gradients_fd,
    )

    __all__.extend(
        [
            "CompositionalLoRAPolicy",
            "COSTARSIController",
            "run_costar_si_lifecycle_benchmark",
            "verify_policy_gradients_fd",
        ]
    )
