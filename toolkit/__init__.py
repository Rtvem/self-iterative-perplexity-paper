"""Plug-and-play engineering primitives & turnkey engine backing CLRA-Local (CLRA-32B).

Modules:
  - tsvm_lora_merge: Norm-equalized Polar TSV-M & Fisher-Whitened TSV-M + rank-r compression.
  - extract_activation_rms: Diagonal K-FAC activation RMS collector (PyTorch hooks + pure-NumPy API).
  - fixed_anchor_kl: Fixed-anchor KL guardrail, asymmetric token weighting, and DV CoT length-tax monitor.
  - cascaded_verifier: Tier-1 deterministic AST/subprocess sandbox + Tier-2 PRM test-time compute engine.
  - clra_calibrator: Finite-sample ANOVA rho, Crossover, Clopper-Pearson GO/NO-GO, and Quantization KL audit.
  - adaptive_ttc_scheduler: Globally optimal Gittins Index TTC scheduler, Smith's Rule cascade, speculative check.
  - clra_engine: Unified end-to-end orchestrator, AST/BM25 repo virtualizer, JSONL logger, and OpenAI proxy.
  - halo_async_rl_bridge: Halo 1.3.0 async-GRPO geo-band, breaker M*, Top-K score centering, and MoE replay calibrator.
  - multiskill_posttraining: DOP-GRPO, HC-FMerge, MoE routing merge, closed-loop drift cancellation, and Goodhart Peak Law.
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
from .extract_activation_rms import (
    RunningRMSAccumulator,
    compute_activation_rms_np,
    extract_hf_activation_rms,
)
from .clra_engine import (
    ASTRepoVirtualizer,
    CLRAEngine,
    CLRAEngineConfig,
    CLRATask,
    VerifierStage,
    create_openai_proxy_server,
    serve_openai_proxy,
)
from .halo_async_rl_bridge import (
    audit_halo_metrics,
    audit_halo_metrics_jsonl,
    audit_k3_clamp_and_moe_replay,
    audit_score_centering,
    optimal_breaker_threshold,
    optimal_geo_band,
    render_halo_grpo_yaml,
)
from .multiskill_posttraining import (
    GoodhartPeakMonitor,
    GoodhartPeakReport,
    HCFMergeReport,
    anderson_duffin_parallel_sum,
    bhattacharyya_routing_coeff,
    closed_loop_sequential_hc_fmerge,
    compute_dop_grpo_advantages,
    compute_grpo_advantages,
    cross_ratio_refusal_audit,
    damped_anchor_schedule,
    goodhart_peak_analysis,
    harmonic_routing_overlap,
    hc_fmerge_lora,
    homogeneity_probability,
    moe_routing_hc_fmerge,
    operator_covariance_laplacian,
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
    "RunningRMSAccumulator",
    "compute_activation_rms_np",
    "extract_hf_activation_rms",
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
    "ASTRepoVirtualizer",
    "CLRAEngine",
    "CLRAEngineConfig",
    "CLRATask",
    "VerifierStage",
    "create_openai_proxy_server",
    "serve_openai_proxy",
    "optimal_geo_band",
    "optimal_breaker_threshold",
    "audit_score_centering",
    "audit_k3_clamp_and_moe_replay",
    "audit_halo_metrics",
    "audit_halo_metrics_jsonl",
    "render_halo_grpo_yaml",
    "GoodhartPeakMonitor",
    "GoodhartPeakReport",
    "HCFMergeReport",
    "anderson_duffin_parallel_sum",
    "bhattacharyya_routing_coeff",
    "closed_loop_sequential_hc_fmerge",
    "compute_dop_grpo_advantages",
    "compute_grpo_advantages",
    "cross_ratio_refusal_audit",
    "damped_anchor_schedule",
    "goodhart_peak_analysis",
    "harmonic_routing_overlap",
    "hc_fmerge_lora",
    "homogeneity_probability",
    "moe_routing_hc_fmerge",
    "operator_covariance_laplacian",
]
