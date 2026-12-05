#!/usr/bin/env python3
"""1-Command CPU Quickstart Showcasing All CLRA-Local Engineering Primitives & Engine."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from toolkit.tsvm_lora_merge import merge_lora_fisher_tsvm, run_demo as run_tsvm_demo
from toolkit.extract_activation_rms import run_demo as run_rms_demo
from toolkit.fixed_anchor_kl import run_demo as run_kl_demo
from toolkit.cascaded_verifier import run_demo as run_cascade_demo
from toolkit.clra_calibrator import run_demo as run_calibrator_demo
from toolkit.adaptive_ttc_scheduler import run_demo as run_gittins_demo
from toolkit.clra_engine import run_demo as run_engine_demo
from toolkit.halo_async_rl_bridge import run_demo as run_halo_bridge_demo
from toolkit.multiskill_posttraining import run_demo as run_multiskill_demo


def main() -> int:
    print("=== 1. Norm-Equalized Polar TSV-M LoRA Merge (tab:excluded_known #6 / ex-Thm 4.7) ===")
    run_tsvm_demo()
    print("\n=== 2. Fixed-Anchor KL Guard & DV Length-Tax Monitor (Thm 4.6(d) & tab:excluded_known #3-4) ===")
    run_kl_demo()
    print("\n=== 3. Tier-1 AST/Subprocess + Tier-2 PRM Cascade (Thm 4.2(a,c) & tab:excluded_known #7-8) ===")
    run_cascade_demo()
    print("\n=== 4. Finite-Sample ANOVA, Crossover & Quantization Audit (Thm 4.2(a-b) & tab:excluded_known #10-11) ===")
    run_calibrator_demo()
    print("\n=== 5. Optimal Gittins TTC Scheduler & Fisher-Whitened TSV-M (Thms 4.2(d), 4.3(a-b) & tab:excluded_known #12) ===")
    run_gittins_demo()
    rng = __import__("numpy").random.default_rng(42)
    act_rms = __import__("numpy").sqrt(__import__("numpy").geomspace(4000.0, 1.0, 64))
    B1 = rng.normal(scale=0.05, size=(64, 8)).astype(__import__("numpy").float32)
    A1 = rng.normal(scale=0.05, size=(8, 64)).astype(__import__("numpy").float32)
    B2 = rng.normal(scale=0.05, size=(64, 8)).astype(__import__("numpy").float32)
    A2 = rng.normal(scale=0.05, size=(8, 64)).astype(__import__("numpy").float32)
    _, _, frep = merge_lora_fisher_tsvm(
        [(B1, A1), (B2, A2)],
        activation_rms=act_rms,
        branch_gains=[2.0, 1.0],
        kl_budget=0.06,
        target_rank=8,
    )
    print(f"[Fisher-TSVM] zero_latency_rank={frep.target_rank}, fisher_cross={frep.kl_cross_fisher:.2e}, comp_KL_speedup={frep.kl_compression_speedup}x")
    print("\n=== 6. Turnkey Activation RMS Collector & End-to-End CLRA-Local Engine ===")
    run_rms_demo()
    run_engine_demo()
    print("\n=== 7. Halo 1.3.0 Async Multi-Turn RL Stability Bridge (Theorem 4.4) ===")
    run_halo_bridge_demo()
    print("\n=== 8. Multi-Skill Anchored RLVR & Consolidation (Theorems 4.3(c-d), 4.5, 4.6(b-d)) ===")
    run_multiskill_demo()
    print("\nQUICKSTART_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
