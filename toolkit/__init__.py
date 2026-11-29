"""Plug-and-play engineering primitives backing the CLRA-32B architecture.

Modules:
  - tsvm_lora_merge: Norm-equalized Polar Task Singular Vector Merging (TSV-M) for LoRA adapters.
  - fixed_anchor_kl: Fixed-anchor KL guardrail, asymmetric token weighting, and DV CoT length-tax monitor.
  - cascaded_verifier: Tier-1 deterministic AST/subprocess sandbox + Tier-2 PRM test-time compute engine.
"""

from .tsvm_lora_merge import (
    TSVMReport,
    load_safetensors_as_numpy,
    save_numpy_as_safetensors,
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

__all__ = [
    "TSVMReport",
    "load_safetensors_as_numpy",
    "save_numpy_as_safetensors",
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
]
