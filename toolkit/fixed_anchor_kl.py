#!/usr/bin/env python3
"""Fixed-Anchor KL Guardrail, Asymmetric SFT Loss & CoT Length-Tax Monitor.

Implements Theorem 4.6(d) (Fixed-Anchor Contraction D_KL(P_t || P_0) < 1/lambda; ex-Thm 4.5(c) / tab:excluded_known #4)
and tab:excluded_known #3 / ex-Thm 4.4 (Donsker-Varadhan CoT length-compression KL tax warning).

Works standalone with NumPy for evaluation/telemetry or drops into PyTorch
training loops (`FixedAnchorKLLoss`) whenever `torch` is installed.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


@dataclass
class FixedAnchorKLConfig:
    lam: float = 0.08
    max_abs_tok_kl: float = 0.06
    estimator: str = "schulman_k3"  # {"schulman_k3", "forward", "reverse"}
    w_think: float = 0.35
    w_ans: float = 1.0
    cot_mu_on: float = 5487.5
    cot_sigma: float = 1800.0
    max_cot_length_tax: float = 0.05
    patience: int = 1


@dataclass
class KLStepMetrics:
    step: int
    kl_tok: float
    kl_abs_tok: float
    task_loss: float
    total_loss: float
    anchor_ceiling_1_over_lam: float
    cot_length_tax_nats: float
    should_stop: bool
    reason: str = ""


def _log_softmax_np(logits: np.ndarray) -> np.ndarray:
    x = logits - np.max(logits, axis=-1, keepdims=True)
    return x - np.log(np.sum(np.exp(x), axis=-1, keepdims=True))


def compute_token_kl_np(
    policy_logits: np.ndarray,
    anchor_logits: np.ndarray,
    mask: Optional[np.ndarray] = None,
    estimator: str = "schulman_k3",
    sampled_token_ids: Optional[np.ndarray] = None,
) -> float:
    """Compute mean token KL divergence D_KL(P || P_0) or Schulman k3 estimator.

    Args:
      policy_logits: Array of shape [..., V].
      anchor_logits: Reference frozen-anchor W_0 logits of shape [..., V].
      mask: Optional float/bool completion mask of shape [...].
      estimator:
        - "reverse": exact sum P * (log P - log P_0)
        - "forward": exact sum P_0 * (log P_0 - log P)
        - "schulman_k3": unbiased nonnegative k3 = exp(log r) - 1 - log r on
          sampled tokens (or exact reverse KL sum P * (log P - log P_0) over
          the full distribution when sampled_token_ids is None, avoiding
          log-ratio clipping distortion).
    """
    lp = _log_softmax_np(np.asarray(policy_logits, dtype=np.float64))
    lp0 = _log_softmax_np(np.asarray(anchor_logits, dtype=np.float64))

    if estimator == "reverse":
        p = np.exp(lp)
        tok_kl = np.sum(p * (lp - lp0), axis=-1)
    elif estimator == "forward":
        p0 = np.exp(lp0)
        tok_kl = np.sum(p0 * (lp0 - lp), axis=-1)
    elif estimator == "schulman_k3":
        if sampled_token_ids is not None:
            ids = np.asarray(sampled_token_ids, dtype=np.int64)
            lp_tok = np.take_along_axis(lp, ids[..., None], axis=-1)[..., 0]
            lp0_tok = np.take_along_axis(lp0, ids[..., None], axis=-1)[..., 0]
            log_ratio = np.clip(lp0_tok - lp_tok, -20.0, 20.0)
            tok_kl = np.exp(log_ratio) - 1.0 - log_ratio
        else:
            p = np.exp(lp)
            with np.errstate(invalid="ignore"):
                safe_diff = np.where(p > 0.0, lp - lp0, 0.0)
            tok_kl = np.sum(p * safe_diff, axis=-1)
    else:
        raise ValueError(f"Unknown KL estimator: {estimator!r}")

    if mask is not None:
        m = np.asarray(mask, dtype=np.float64)
        denom = float(np.sum(m))
        return float(np.sum(tok_kl * m) / max(denom, 1e-12))
    return float(np.mean(tok_kl))


def compute_asymmetric_sft_loss_np(
    logits: np.ndarray,
    targets: np.ndarray,
    is_think_mask: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    w_think: float = 0.35,
    w_ans: float = 1.0,
) -> float:
    """Asymmetric SFT cross-entropy separating <think> weight from tool/answer weight."""
    lp = _log_softmax_np(np.asarray(logits, dtype=np.float64))
    tgt = np.asarray(targets, dtype=np.int64)
    nll = -np.take_along_axis(lp, tgt[..., None], axis=-1)[..., 0]
    w = np.where(np.asarray(is_think_mask, dtype=bool), w_think, w_ans)
    if valid_mask is not None:
        w = w * np.asarray(valid_mask, dtype=np.float64)
    return float(np.sum(nll * w) / max(float(np.sum(w)), 1e-12))


def estimate_cot_length_kl_tax(
    mu_policy: float,
    mu_anchor: float = 5487.5,
    sigma_anchor: float = 1800.0,
) -> float:
    """Lower bound on conditional KL(P(.|A) || P_0(.|A)) due to CoT length shift (tab:excluded_known #3 / ex-Thm 4.4)."""
    if sigma_anchor <= 0.0:
        raise ValueError("sigma_anchor must be positive")
    return float(((mu_anchor - mu_policy) ** 2) / (2.0 * (sigma_anchor ** 2)))


class FixedAnchorKLMonitor:
    """Tracks fixed-anchor W_0 divergence and emits early-stop + CoT-tax signals."""

    def __init__(self, config: Optional[FixedAnchorKLConfig] = None) -> None:
        self.cfg = config or FixedAnchorKLConfig()
        self.breach_streak = 0
        self.history: List[KLStepMetrics] = []

    def step_np(
        self,
        step: int,
        policy_logits: np.ndarray,
        anchor_logits: np.ndarray,
        targets: np.ndarray,
        is_think_mask: np.ndarray,
        valid_mask: Optional[np.ndarray] = None,
        mean_cot_tokens: Optional[float] = None,
    ) -> KLStepMetrics:
        kl_tok = compute_token_kl_np(
            policy_logits,
            anchor_logits,
            mask=valid_mask,
            estimator=self.cfg.estimator,
            sampled_token_ids=targets if self.cfg.estimator == "schulman_k3" else None,
        )
        kl_abs = abs(kl_tok)
        task_loss = compute_asymmetric_sft_loss_np(
            policy_logits,
            targets,
            is_think_mask=is_think_mask,
            valid_mask=valid_mask,
            w_think=self.cfg.w_think,
            w_ans=self.cfg.w_ans,
        )
        total_loss = task_loss + self.cfg.lam * kl_tok

        if kl_abs > self.cfg.max_abs_tok_kl:
            self.breach_streak += 1
        else:
            self.breach_streak = 0

        tax = (
            estimate_cot_length_kl_tax(mean_cot_tokens, self.cfg.cot_mu_on, self.cfg.cot_sigma)
            if mean_cot_tokens is not None
            else 0.0
        )

        reasons: List[str] = []
        should_stop = False
        if self.breach_streak >= self.cfg.patience:
            should_stop = True
            reasons.append(
                f"|D_KL|={kl_abs:.5f} > ceiling {self.cfg.max_abs_tok_kl:.4f} "
                f"for {self.breach_streak} check(s)"
            )
        if tax > self.cfg.max_cot_length_tax:
            reasons.append(
                f"CoT length tax={tax:.4f} nats/solve > {self.cfg.max_cot_length_tax:.3f} (off-policy compression)"
            )

        metrics = KLStepMetrics(
            step=step,
            kl_tok=round(kl_tok, 6),
            kl_abs_tok=round(kl_abs, 6),
            task_loss=round(task_loss, 6),
            total_loss=round(total_loss, 6),
            anchor_ceiling_1_over_lam=round(1.0 / self.cfg.lam, 4) if self.cfg.lam > 0 else float("inf"),
            cot_length_tax_nats=round(tax, 6),
            should_stop=should_stop,
            reason="; ".join(reasons),
        )
        self.history.append(metrics)
        return metrics


# Optional drop-in PyTorch loss for live Hugging Face / TRL training runs
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class FixedAnchorKLLoss(nn.Module):
        """PyTorch drop-in objective: L_asym(think/ans) + lambda * k3_KL(P || P0)."""

        def __init__(self, lam: float = 0.08, w_think: float = 0.35, w_ans: float = 1.0) -> None:
            super().__init__()
            self.lam = lam
            self.w_think = w_think
            self.w_ans = w_ans

        def forward(
            self,
            policy_logits: "torch.Tensor",
            frozen_anchor_logits: "torch.Tensor",
            labels: "torch.Tensor",
            is_think_mask: "torch.Tensor",
        ) -> Dict[str, "torch.Tensor"]:
            valid = labels != -100
            safe_labels = labels.clamp(min=0)
            lp = F.log_softmax(policy_logits.float(), dim=-1)
            with torch.no_grad():
                lp0 = F.log_softmax(frozen_anchor_logits.float(), dim=-1)

            lp_tok = lp.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
            lp0_tok = lp0.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)

            # Schulman k3 unbiased nonnegative KL estimator against fixed anchor W_0
            log_ratio = (lp0_tok - lp_tok).clamp(-20.0, 20.0)
            tok_kl = torch.exp(log_ratio) - 1.0 - log_ratio

            weights = torch.where(is_think_mask.bool(), self.w_think, self.w_ans) * valid.float()
            nll = -lp_tok
            sft_loss = (nll * weights).sum() / weights.sum().clamp(min=1.0)
            mean_kl = (tok_kl * valid.float()).sum() / valid.float().sum().clamp(min=1.0)
            total = sft_loss + self.lam * mean_kl
            return {"loss": total, "sft_loss": sft_loss.detach(), "anchor_kl": mean_kl.detach()}

except ImportError:
    FixedAnchorKLLoss = None  # type: ignore


def run_demo() -> None:
    rng = np.random.default_rng(42)
    B, T, V = 4, 24, 32
    anchor_logits = rng.normal(scale=1.5, size=(B, T, V))
    targets = np.argmax(anchor_logits, axis=-1)
    is_think = np.zeros((B, T), dtype=bool)
    is_think[:, :12] = True

    cfg = FixedAnchorKLConfig(lam=0.08, max_abs_tok_kl=0.06, patience=1)
    mon_on = FixedAnchorKLMonitor(cfg)
    mon_off = FixedAnchorKLMonitor(cfg)

    on_policy_logs = []
    off_policy_logs = []
    for step, eps in enumerate([0.05, 0.12, 0.20, 0.28, 0.36], start=1):
        # On-policy bounded perturbation near W_0 preserving mu_on ~ 5110
        pol_on = anchor_logits + eps * rng.normal(size=(B, T, V))
        m_on = mon_on.step_np(step, pol_on, anchor_logits, targets, is_think, mean_cot_tokens=5110.5)
        on_policy_logs.append(m_on.__dict__)

        # Off-policy aggressive drift compressing reasoning to 4568 tokens
        pol_off = anchor_logits + (2.4 * eps) * rng.normal(size=(B, T, V))
        m_off = mon_off.step_np(step, pol_off, anchor_logits, targets, is_think, mean_cot_tokens=4568.0)
        off_policy_logs.append(m_off.__dict__)

    print(json.dumps({"on_policy_safe_run": on_policy_logs, "off_policy_early_stop_run": off_policy_logs}, indent=2))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Fixed-Anchor KL Guardrail & CoT Tax Monitor")
    parser.add_argument("--demo", action="store_true", help="Run synthetic on-policy vs off-policy KL guard demo")
    args = parser.parse_args(argv)
    if args.demo:
        run_demo()
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
