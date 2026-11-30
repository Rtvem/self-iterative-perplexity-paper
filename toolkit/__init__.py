"""Plug-and-play engineering primitives backing the CLRA-32B architecture.

Modules:
  - tsvm_lora_merge: Norm-equalized Polar TSV-M & Fisher-Whitened TSV-M + rank-r compression.
  - fixed_anchor_kl: Fixed-anchor KL guardrail, asymmetric token weighting, and DV CoT length-tax monitor.
  - cascaded_verifier: Tier-1 deterministic AST/subprocess sandbox + Tier-2 PRM test-time compute engine.
  - clra_calibrator: Finite-sample ANOVA rho, Crossover, Clopper-Pearson GO/NO-GO, and Quantization KL audit.
  - adaptive_ttc_scheduler: Globally optimal Gittins Index TTC scheduler, Smith's Rule cascade, speculative check.
"""

from .tsvm_lora_merge import (
    FisherTSVMReport,
    TSVMReport,
    compute_kl_optimal_scales,
    load_safetensors_as_numpy,
    save_numpy_as_safetensors,
    merge_lora_fisher_tsvm,
    merge_lora_matrices,
    merge_peft_adapters,
)
from .fixed_anchor_kl import (
    FixedAnchorKLConfig,
    FixedAnchorKLMonitor,
    KLStepMetrics,
    compute_token_kl_np,
    estimate_cot_length_kl_tax,
)
from .cascaded_verifier import (
    CandidateResult,
    CascadedTestTimeEngine,
    DeterministicCodeSandbox,
    NeuralPRMVerifier,
    OpenAICompatibleGenerator,
    SandboxResult,
    frechet_hoeffding_safe,
    soundness_barrier_report,
)
from .clra_calibrator import (
    audit_quantization_and_truncation,
    beta_bernoulli_pass_k,
    calibrate_jsonl,
    certify_soundness_barrier,
    clopper_pearson_ci,
    estimate_unbiased_rho,
    load_rollouts_jsonl,
    predict_pass_k_crossover,
)
from .adaptive_ttc_scheduler import (
    GittinsTTCScheduler,
    TaskPrior,
    bayesian_hazard,
    expected_compute_closed_form,
    optimal_cascade_order,
    optimal_stopping_cap,
    speculative_escalation_check,
)

__all__ = [
    "FisherTSVMReport",
    "TSVMReport",
    "compute_kl_optimal_scales",
    "load_safetensors_as_numpy",
    "save_numpy_as_safetensors",
    "merge_lora_fisher_tsvm",
    "merge_lora_matrices",
    "merge_peft_adapters",
    "FixedAnchorKLConfig",
    "FixedAnchorKLMonitor",
    "KLStepMetrics",
    "compute_token_kl_np",
    "estimate_cot_length_kl_tax",
    "CandidateResult",
    "CascadedTestTimeEngine",
    "DeterministicCodeSandbox",
    "NeuralPRMVerifier",
    "OpenAICompatibleGenerator",
    "SandboxResult",
    "frechet_hoeffding_safe",
    "soundness_barrier_report",
    "audit_quantization_and_truncation",
    "beta_bernoulli_pass_k",
    "calibrate_jsonl",
    "certify_soundness_barrier",
    "clopper_pearson_ci",
    "estimate_unbiased_rho",
    "load_rollouts_jsonl",
    "predict_pass_k_crossover",
    "GittinsTTCScheduler",
    "TaskPrior",
    "bayesian_hazard",
    "expected_compute_closed_form",
    "optimal_cascade_order",
    "optimal_stopping_cap",
    "speculative_escalation_check",
]
