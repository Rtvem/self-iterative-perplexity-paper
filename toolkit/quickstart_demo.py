#!/usr/bin/env python3
"""1-Command CPU Quickstart Showcasing All 4 CLRA-32B Engineering Primitives."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from toolkit.tsvm_lora_merge import run_demo as run_tsvm_demo
from toolkit.fixed_anchor_kl import run_demo as run_kl_demo
from toolkit.cascaded_verifier import run_demo as run_cascade_demo
from toolkit.clra_calibrator import run_demo as run_calibrator_demo


def main() -> int:
    print("=== 1. Norm-Equalized Polar TSV-M LoRA Merge (Theorem 4.7) ===")
    run_tsvm_demo()
    print("\n=== 2. Fixed-Anchor KL Guard & DV Length-Tax Monitor (Theorems 4.4 & 4.5) ===")
    run_kl_demo()
    print("\n=== 3. Tier-1 AST/Subprocess + Tier-2 PRM Cascade (Theorems 4.8 & 4.9) ===")
    run_cascade_demo()
    print("\n=== 4. Finite-Sample ANOVA, Crossover & Quantization Audit (Theorems 4.11 & 4.12) ===")
    run_calibrator_demo()
    print("\nQUICKSTART_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
