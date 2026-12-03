"""Conversational Continual Learning package (Paper III)."""

from .conversational_theory import (
    VilleMDLGate,
    clairvoyance_dpi_bounds,
    conversational_turn_upper_bound,
    coupled_human_ai_stationary,
    damped_opcd_target,
    fano_scalar_turn_lower_bound,
    fg_csd_two_stage_update,
    fisher_nullspace_project,
    fisher_pareto_update,
    markov_burst_exact_mse,
    scalar_le_cam_lower_bound,
    simulate_coupled_human_ai,
    simulate_markov_burst_sgd,
    simulate_ville_gate_mc,
    ville_eprocess_step,
)
from .converse_cl_engine import (
    BilinearLoRAConversationalModel,
    ConverseCLAgent,
    run_conversational_continual_benchmark,
)

__all__ = [
    "VilleMDLGate",
    "clairvoyance_dpi_bounds",
    "conversational_turn_upper_bound",
    "coupled_human_ai_stationary",
    "damped_opcd_target",
    "fano_scalar_turn_lower_bound",
    "fg_csd_two_stage_update",
    "fisher_nullspace_project",
    "fisher_pareto_update",
    "markov_burst_exact_mse",
    "scalar_le_cam_lower_bound",
    "simulate_coupled_human_ai",
    "simulate_markov_burst_sgd",
    "simulate_ville_gate_mc",
    "ville_eprocess_step",
    "BilinearLoRAConversationalModel",
    "ConverseCLAgent",
    "run_conversational_continual_benchmark",
]
