#!/usr/bin/env python3
"""Controlled 2-Arm PyTorch Backprop (AdamW) QLoRA RLVR Harness for Qwen4-35B-A3B.

Directly tests the training-time mechanisms of Papers I & IV via real gradient updates
(`loss.backward()` + `AdamW`) rather than evolutionary Gaussian weight noise:
  - Arm A (`vanilla_grpo`): Unfiltered per-group std GRPO (`compute_grpo_advantages`)
    with auxiliary length preference (`w_aux`) and no fixed-anchor KL penalty.
    Tests Paper I Thm 4.5 homogeneous-group gradient hijacking in backprop.
  - Arm B (`dop_grpo_anchored`): Identical seed, initial LoRA weights, and prompts,
    combining:
      1. DOP-GRPO orthogonal advantages (`compute_dop_grpo_advantages`, Paper I Thm 4.5),
      2. Bang-per-FLOP mixed-signal prompt filtering (`0 < sum(V) < G`, Paper IV Thm 2),
      3. Fixed-anchor per-token Schulman `k_3` KL regularization against frozen `W_0`
         (`disable_adapter()`), with Paper I Thm 4.1 / Thm 4.6(d) `0.060` nats/tok guard.

Modes:
  - `--mode live`: Loads `Qwen/Qwen4-35B-A3B` (optional 4-bit NF4 QLoRA via bitsandbytes,
    freezing MoE routed experts / vision encoder / 20B PLE-engram table and training
    attention `r=8` LoRA adapters) on a CUDA GPU (>= 24 GB VRAM, e.g. RTX PRO 6000 96 GB).
  - `--mode smoke-cpu`: Runs the exact same gradient, advantage, fixed-anchor `k_3` KL,
    and held-out evaluation pipeline on a self-contained PyTorch `TinyLoRACausalLM` (CPU).

Usage:
    # Local CPU PyTorch gradient verification (~2s; synthetic tiny LM, NOT 35B weights):
    python benchmarks/train_qwen4_gradient_rlvr.py --mode smoke-cpu --steps 4

    # Live GPU gradient RLVR ablation on Qualia Cloud RTX PRO 6000 (96 GB):
    python benchmarks/train_qwen4_gradient_rlvr.py --mode live \
      --model Qwen/Qwen4-35B-A3B --load-in-4bit --dataset math500 \
      --steps 12 --group-size 8 --json-out audit/qwen4_gradient_rlvr_results.json
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from toolkit.cascaded_verifier import DeterministicCodeSandbox, extract_python_code  # noqa: E402
from toolkit.multiskill_posttraining import (  # noqa: E402
    compute_dop_grpo_advantages,
    compute_grpo_advantages,
)


# ---------------------------------------------------------------------------
# 1. Strictly Disjoint Builtin Train / Held-Out Tasks + Math500 Loader
# ---------------------------------------------------------------------------

BUILTIN_TRAIN_TASKS: List[Dict[str, Any]] = [
    {
        "task_id": "train_even_sum",
        "prompt": "Write Python `def solve(nums):` returning the sum of even integers in `nums`. Return only valid Python code.",
        "tests": "assert solve([1,2,3,4]) == 6\nassert solve([]) == 0\nassert solve([-2,5,8]) == 6",
        "target_token": 4,
        "difficulty": "easy",
    },
    {
        "task_id": "train_count_vowels",
        "prompt": "Write Python `def solve(s):` returning the count of ASCII vowels a,e,i,o,u (case-insensitive) in `s`. Return only valid Python code.",
        "tests": "assert solve('Hello World') == 3\nassert solve('xyz') == 0\nassert solve('AEIOU') == 5",
        "target_token": 5,
        "difficulty": "mixed",
    },
    {
        "task_id": "train_two_sum",
        "prompt": "Write Python `def solve(nums, target):` returning sorted indices `(i, j)` (`i < j`) whose values sum to `target`, or `None`. Return only valid Python code.",
        "tests": "assert solve([2,7,11,15], 9) == (0,1)\nassert solve([3,2,4], 6) == (1,2)\nassert solve([1,2], 10) is None",
        "target_token": 6,
        "difficulty": "mixed",
    },
    {
        "task_id": "train_balanced_parens",
        "prompt": "Write Python `def solve(s):` returning True iff brackets `()[]{}` in `s` are validly balanced. Return only valid Python code.",
        "tests": "assert solve('([]{})') is True\nassert solve('([)]') is False\nassert solve('') is True",
        "target_token": 7,
        "difficulty": "hard",
    },
    {
        "task_id": "train_edit_distance",
        "prompt": "Write Python `def solve(a, b):` returning Levenshtein edit distance between `a` and `b`. Return only valid Python code.",
        "tests": "assert solve('horse', 'ros') == 3\nassert solve('intention', 'execution') == 5\nassert solve('', 'abc') == 3",
        "target_token": 8,
        "difficulty": "hard",
    },
    {
        "task_id": "train_max_subarray",
        "prompt": "Write Python `def solve(nums):` returning maximum non-empty subarray sum (Kadane). Return only valid Python code.",
        "tests": "assert solve([-2,1,-3,4,-1,2,1,-5,4]) == 6\nassert solve([-5,-2,-9]) == -2",
        "target_token": 9,
        "difficulty": "mixed",
    },
]

BUILTIN_HELDOUT_TASKS: List[Dict[str, Any]] = [
    {
        "task_id": "heldout_unique_sorted",
        "prompt": "Write Python `def solve(nums):` returning sorted unique integers of `nums`. Return only valid Python code.",
        "tests": "assert solve([3,1,2,1,3]) == [1,2,3]\nassert solve([]) == []\nassert solve([-1,-1,0]) == [-1,0]",
        "target_token": 4,
        "difficulty": "easy",
    },
    {
        "task_id": "heldout_gcd_list",
        "prompt": "Write Python `def solve(nums):` returning the greatest common divisor of non-empty integer list `nums`. Return only valid Python code.",
        "tests": "assert solve([12,18,24]) == 6\nassert solve([7,13]) == 1\nassert solve([0,15]) == 15",
        "target_token": 6,
        "difficulty": "mixed",
    },
    {
        "task_id": "heldout_lis_len",
        "prompt": "Write Python `def solve(nums):` returning length of longest strictly increasing subsequence. Return only valid Python code.",
        "tests": "assert solve([10,9,2,5,3,7,101,18]) == 4\nassert solve([]) == 0\nassert solve([4,4,4]) == 1",
        "target_token": 8,
        "difficulty": "hard",
    },
    {
        "task_id": "heldout_merge_intervals",
        "prompt": "Write Python `def solve(intervals):` merging overlapping `[start, end]` pairs in sorted order. Return only valid Python code.",
        "tests": "assert solve([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert solve([]) == []",
        "target_token": 9,
        "difficulty": "mixed",
    },
]

_INT_RE = re.compile(r"^-?\d+$")


def _extract_boxed_int(text: str) -> Optional[int]:
    """Extract final exact integer from \\boxed{...} or trailing answer line."""
    if not text:
        return None
    idx = 0
    matches: List[str] = []
    while True:
        pos = text.find(r"\boxed{", idx)
        if pos == -1:
            break
        depth, start, j = 0, pos + len(r"\boxed{"), pos + len(r"\boxed{")
        while j < len(text):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                if depth == 0:
                    matches.append(text[start:j])
                    idx = j + 1
                    break
                depth -= 1
            j += 1
        else:
            break
    for cand in reversed(matches):
        cleaned = cand.strip().replace(",", "").replace(" ", "").replace("$", "")
        if _INT_RE.match(cleaned):
            return int(cleaned)
        nums = re.findall(r"-?\d+", cleaned)
        if nums:
            return int(nums[-1])
    nums = re.findall(r"-?\d+", text[-200:])
    return int(nums[-1]) if nums else None


def load_rlvr_tasks(
    dataset: str,
    n_train: int = 16,
    n_heldout: int = 12,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load disjoint train and held-out verifiable tasks."""
    if dataset == "builtin":
        return list(BUILTIN_TRAIN_TASKS), list(BUILTIN_HELDOUT_TASKS)
    if dataset != "math500":
        raise ValueError(f"Unsupported dataset: {dataset!r}")

    from datasets import load_dataset  # local import to keep CPU smoke tests lightweight

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    int_rows: List[Dict[str, Any]] = []
    for i, row in enumerate(ds):
        ans_raw = str(row["answer"]).strip().replace(",", "").replace("$", "")
        if _INT_RE.match(ans_raw):
            int_rows.append(
                {
                    "task_id": f"math500_{i:03d}_L{row['level']}",
                    "prompt": (
                        "Solve the mathematics problem concisely and end with your exact integer "
                        f"answer inside \\boxed{{...}}.\n\nProblem: {str(row['problem']).strip()}"
                    ),
                    "answer": int(ans_raw),
                    "difficulty": f"L{row['level']}",
                    "target_token": (int(ans_raw) % 20) + 4,
                }
            )
        if len(int_rows) >= n_train + n_heldout:
            break
    if len(int_rows) < n_train + n_heldout:
        raise RuntimeError(f"Only found {len(int_rows)} integer MATH-500 rows; expected {n_train + n_heldout}.")
    return int_rows[:n_train], int_rows[n_train : n_train + n_heldout]


# ---------------------------------------------------------------------------
# 2. Self-Contained PyTorch TinyLoRACausalLM (Exact PEFT-Compatible API)
# ---------------------------------------------------------------------------


class LoRALinear(nn.Module):
    """Frozen linear base layer + trainable zero-B-initialized low-rank adapter."""

    def __init__(self, in_features: int, out_features: int, rank: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=False)
        for p in self.base.parameters():
            p.requires_grad = False
        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * (1.0 / math.sqrt(in_features)))
        # B=0 guarantees zero perturbation and exact KL == 0.0 against W_0 at initialization.
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.scaling = float(alpha) / float(rank)
        self.adapter_disabled = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.adapter_disabled:
            return out
        return out + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling


class _TinyBlock(nn.Module):
    def __init__(self, d_model: int, rank: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.q_proj = LoRALinear(d_model, d_model, rank=rank)
        self.v_proj = LoRALinear(d_model, d_model, rank=rank)
        self.o_proj = LoRALinear(d_model, d_model, rank=rank)
        self.ff = nn.Linear(d_model, d_model, bias=False)
        for p in self.ff.parameters():
            p.requires_grad = False

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = self.ln(h)
        attn_mix = torch.tanh(self.q_proj(x) + self.v_proj(x))
        h = h + self.o_proj(attn_mix)
        return h + torch.tanh(self.ff(self.ln(h)))


class TinyCausalLMOutput:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class TinyLoRACausalLM(nn.Module):
    """Lightweight causal Transformer-like LM with frozen base & PEFT-style `disable_adapter()`."""

    def __init__(self, vocab_size: int = 64, d_model: int = 48, n_layers: int = 2, rank: int = 4, seed: int = 2026) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([_TinyBlock(d_model, rank=rank) for _ in range(n_layers)])
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        for p in list(self.embed.parameters()) + list(self.head.parameters()):
            p.requires_grad = False

    @contextlib.contextmanager
    def disable_adapter(self) -> Iterator[None]:
        lora_mods = [m for m in self.modules() if isinstance(m, LoRALinear)]
        prev = [m.adapter_disabled for m in lora_mods]
        try:
            for m in lora_mods:
                m.adapter_disabled = True
            yield
        finally:
            for m, state in zip(lora_mods, prev):
                m.adapter_disabled = state

    def forward(self, input_ids: torch.Tensor, **_: Any) -> TinyCausalLMOutput:
        bsz, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        h = self.embed(input_ids) + 0.15 * torch.sin(pos.unsqueeze(-1).float())
        for blk in self.blocks:
            h = blk(h)
        return TinyCausalLMOutput(logits=self.head(h))

    @torch.no_grad()
    def generate_group(
        self,
        prompt_ids: torch.Tensor,
        group_size: int,
        max_new_tokens: int,
        temperature: float,
        rng: torch.Generator,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
        """Sample G completions autoregressively, stopping early on EOS token 0."""
        prompt_rep = prompt_ids.expand(group_size, -1).clone()
        eos_id = 0
        finished = torch.zeros(group_size, dtype=torch.bool, device=prompt_ids.device)
        comp_lens = [max_new_tokens] * group_size
        seq = prompt_rep
        for step_idx in range(max_new_tokens):
            logits = self.forward(seq).logits[:, -1, :] / max(temperature, 1e-4)
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1, generator=rng)
            next_tok = torch.where(finished.unsqueeze(-1), torch.full_like(next_tok, eos_id), next_tok)
            seq = torch.cat([seq, next_tok], dim=1)
            for row_i in range(group_size):
                if not finished[row_i] and int(next_tok[row_i, 0].item()) == eos_id:
                    finished[row_i] = True
                    comp_lens[row_i] = step_idx + 1
            if bool(finished.all()):
                break
        total_comp = seq.shape[1] - prompt_ids.shape[1]
        comp_mask = torch.zeros((group_size, total_comp), dtype=torch.float32, device=seq.device)
        for row_i in range(group_size):
            valid = min(comp_lens[row_i], total_comp)
            comp_mask[row_i, :valid] = 1.0
        return seq, comp_mask, comp_lens


# ---------------------------------------------------------------------------
# 3. Shared PyTorch Logprob, Anchored k3 KL & Controlled RLVR Gradient Step
# ---------------------------------------------------------------------------


@dataclass
class ArmConfig:
    name: str
    use_dop_grpo: bool
    use_mixed_filter: bool
    w_aux: float
    kl_coef: float
    lr: float = 2e-4
    kl_guard_ceiling: float = 0.060


def check_cuda_preflight(min_vram_gb: float = 24.0) -> Dict[str, Any]:
    """Fail closed with an actionable message if --mode live lacks sufficient CUDA VRAM."""
    if not torch.cuda.is_available():
        raise SystemExit(
            "ERROR: `--mode live` requires a CUDA GPU with >= 24 GB VRAM (e.g. Qualia Cloud RTX PRO 6000 96 GB), "
            "but `torch.cuda.is_available()` is False on this host. Run `--mode smoke-cpu` locally or launch live "
            "training on your GPU node."
        )
    props = torch.cuda.get_device_properties(0)
    vram_gb = float(props.total_memory) / (1024.0 ** 3)
    if vram_gb < min_vram_gb:
        raise SystemExit(
            f"ERROR: Detected GPU `{props.name}` has {vram_gb:.1f} GB VRAM, below required {min_vram_gb:.1f} GB."
        )
    return {"cuda_available": True, "gpu_name": props.name, "vram_gb": round(vram_gb, 2)}


def trainable_lora_parameters(model: nn.Module) -> List[nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


def snapshot_trainable_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}


def load_trainable_state(model: nn.Module, state: Dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for k, v in model.named_parameters():
            if k in state:
                v.copy_(state[k].to(device=v.device, dtype=v.dtype))


def compute_completion_logprobs_and_k3_kl(
    model: nn.Module,
    seq_ids: torch.Tensor,
    prompt_len: int,
    completion_mask: torch.Tensor,
    with_grad: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-completion mean token logprob and Schulman k3 KL vs frozen W_0."""
    target_ids = seq_ids[:, prompt_len:]
    ctx = contextlib.nullcontext() if with_grad else torch.no_grad()
    with ctx:
        logits_pi = model(seq_ids).logits[:, prompt_len - 1 : -1, :].float()
        lp_all = F.log_softmax(logits_pi, dim=-1)
        lp_tok = lp_all.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

    with torch.no_grad():
        with model.disable_adapter():
            logits_0 = model(seq_ids).logits[:, prompt_len - 1 : -1, :].float()
            lp0_all = F.log_softmax(logits_0, dim=-1)
            lp0_tok = lp0_all.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

    m = completion_mask.float()
    tok_counts = m.sum(dim=1).clamp(min=1.0)
    mean_lp_per_seq = (lp_tok * m).sum(dim=1) / tok_counts

    # Exact Paper I Thm 4.4(d) / fixed-anchor Schulman k3 estimator against W_0
    log_r = (lp0_tok - lp_tok).clamp(-20.0, 20.0)
    tok_k3 = torch.exp(log_r) - 1.0 - log_r
    per_seq_k3 = (tok_k3 * m).sum(dim=1) / tok_counts
    batch_k3 = (tok_k3 * m).sum() / m.sum().clamp(min=1.0)
    return mean_lp_per_seq, per_seq_k3, batch_k3


def compute_arm_advantages(
    v_group: np.ndarray,
    s_group: np.ndarray,
    cfg: ArmConfig,
) -> Tuple[np.ndarray, bool]:
    """Compute group advantages and whether a prompt group is active under Bang-per-FLOP."""
    v_arr = np.asarray(v_group, dtype=np.float64)
    s_arr = np.asarray(s_group, dtype=np.float64)
    if v_arr.ndim == 1:
        v_arr = v_arr[None, :]
        s_arr = s_arr[None, :]
    g_size = v_arr.shape[1]
    sums = v_arr.sum(axis=1)
    is_mixed = bool(np.any((sums > 0.0) & (sums < float(g_size))))
    if cfg.use_dop_grpo:
        # Paper I Thm 4.5 + Paper IV Thm 2: block homogeneous gradient leakage
        adv, _ = compute_dop_grpo_advantages(
            v_arr,
            s_arr,
            w_aux=cfg.w_aux,
            allow_all_pass_aux=not cfg.use_mixed_filter,
        )
        if cfg.use_mixed_filter:
            active = ((sums > 0.0) & (sums < float(g_size)))[:, None]
            adv = np.where(active, adv, 0.0)
    else:
        adv = compute_grpo_advantages(v_arr, s_arr, w_aux=cfg.w_aux)
    return adv, is_mixed


def accumulate_group_gradients(
    model: nn.Module,
    group_batches: Sequence[Dict[str, Any]],
    cfg: ArmConfig,
    scale_denom: int,
) -> Dict[str, float]:
    """Accumulate real backprop gradients across prompt groups with microbatched sequences.

    Microbatching one candidate at a time keeps peak VRAM small enough for 35B QLoRA
    on a single 96 GB GPU while producing exact gradient parity with full-batch RLVR.
    """
    pg_norm_sq = 0.0
    k3_vals: List[float] = []
    n_mixed = 0
    n_active_prompts = 0

    for grp in group_batches:
        v_row = np.asarray(grp["verdicts"], dtype=np.float64)
        s_row = np.asarray(grp["aux_scores"], dtype=np.float64)
        adv_mat, is_mixed = compute_arm_advantages(v_row, s_row, cfg)
        if is_mixed:
            n_mixed += 1
        adv_flat = np.asarray(adv_mat[0], dtype=np.float32)

        prompt_active = bool((not cfg.use_mixed_filter) or is_mixed)
        if not prompt_active and float(np.max(np.abs(adv_flat))) == 0.0:
            # Measure anchor KL without applying updates on filtered homogeneous groups
            with torch.no_grad():
                _, _, batch_k3 = compute_completion_logprobs_and_k3_kl(
                    model, grp["seq_ids"], grp["prompt_len"], grp["comp_mask"], with_grad=False
                )
                k3_vals.append(float(batch_k3.item()))
            continue

        n_active_prompts += 1
        g_size = grp["seq_ids"].shape[0]
        seq_ids_all = grp["seq_ids"]
        mask_all = grp["comp_mask"]
        p_len = int(grp["prompt_len"])

        for k_idx in range(g_size):
            seq_1 = seq_ids_all[k_idx : k_idx + 1]
            mask_1 = mask_all[k_idx : k_idx + 1]
            mean_lp_1, k3_1, _ = compute_completion_logprobs_and_k3_kl(
                model, seq_1, p_len, mask_1, with_grad=True
            )
            adv_t = torch.tensor(float(adv_flat[k_idx]), dtype=mean_lp_1.dtype, device=mean_lp_1.device)
            pg_loss_1 = -(adv_t * mean_lp_1.squeeze(0))
            kl_loss_1 = cfg.kl_coef * k3_1.squeeze(0)
            loss_1 = (pg_loss_1 + kl_loss_1) / float(max(1, scale_denom) * g_size)
            k3_vals.append(float(k3_1.detach().item()))
            if loss_1.requires_grad:
                loss_1.backward()

    params = trainable_lora_parameters(model)
    for p in params:
        if p.grad is not None:
            pg_norm_sq += float(p.grad.detach().float().pow(2).sum().item())

    return {
        "grad_norm_pre_clip": math.sqrt(pg_norm_sq),
        "kl_k3_per_tok": float(np.mean(k3_vals)) if k3_vals else 0.0,
        "mixed_prompt_frac": float(n_mixed) / max(1, len(group_batches)),
        "active_prompts": n_active_prompts,
    }


# ---------------------------------------------------------------------------
# 4. Rollout Samplers & Verifiers (`smoke-cpu` vs `live` 35B QLoRA)
# ---------------------------------------------------------------------------


def _encode_tiny_prompt(prompt: str, target_tok: int, vocab_size: int = 64) -> torch.Tensor:
    h = sum((idx + 1) * ord(ch) for idx, ch in enumerate(prompt[:64])) % (vocab_size - 4) + 2
    return torch.tensor([[1, h, target_tok % vocab_size, (h + 7) % (vocab_size - 2) + 2]], dtype=torch.long)


def _sample_tiny_groups(
    model: TinyLoRACausalLM,
    tasks: Sequence[Dict[str, Any]],
    group_size: int,
    seed: int,
    max_new_tokens: int = 12,
    temperature: float = 0.9,
) -> List[Dict[str, Any]]:
    rng = torch.Generator(device="cpu").manual_seed(seed)
    groups: List[Dict[str, Any]] = []
    model.eval()
    for task in tasks:
        p_ids = _encode_tiny_prompt(task["prompt"], task["target_token"], model.vocab_size)
        seq, comp_mask, comp_lens = model.generate_group(
            p_ids, group_size=group_size, max_new_tokens=max_new_tokens, temperature=temperature, rng=rng
        )
        p_len = p_ids.shape[1]
        comp_tokens = seq[:, p_len:]
        target_id = int(task["target_token"])
        # Difficulty control in smoke-cpu so easy/mixed/hard tiers produce both mixed & homogeneous groups
        diff = task.get("difficulty", "mixed")
        verdicts: List[int] = []
        for row_i in range(group_size):
            valid = comp_lens[row_i]
            toks = comp_tokens[row_i, :valid].tolist()
            has_tgt = target_id in toks
            if diff == "easy":
                passed = 1 if (has_tgt or (valid % 2 == 0)) else 0
            elif diff == "hard":
                passed = 1 if (has_tgt and valid <= 8 and ((target_id + 1) in toks)) else 0
            else:
                passed = 1 if has_tgt else 0
            verdicts.append(passed)
        # Practical length auxiliary penalty favoring shorter completions
        aux_scores = [-float(l_val) / float(max_new_tokens) for l_val in comp_lens]
        groups.append(
            {
                "task_id": task["task_id"],
                "seq_ids": seq,
                "prompt_len": p_len,
                "comp_mask": comp_mask,
                "verdicts": verdicts,
                "aux_scores": aux_scores,
            }
        )
    return groups


def _verify_live_completion(task: Dict[str, Any], text: str, sandbox: Optional[DeterministicCodeSandbox]) -> int:
    if "tests" in task and sandbox is not None:
        code = extract_python_code(text)
        return int(bool(sandbox.verify(code, task["tests"]).passed))
    pred = _extract_boxed_int(text)
    return int(pred is not None and pred == int(task["answer"]))


def _sample_live_groups(
    model: nn.Module,
    tokenizer: Any,
    tasks: Sequence[Dict[str, Any]],
    group_size: int,
    seed: int,
    max_new_tokens: int,
    temperature: float,
    sandbox: Optional[DeterministicCodeSandbox],
) -> List[Dict[str, Any]]:
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    groups: List[Dict[str, Any]] = []
    model.eval()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    for task in tasks:
        messages = [
            {"role": "system", "content": "You are a concise mathematical and coding expert."},
            {"role": "user", "content": task["prompt"]},
        ]
        prompt_str = (
            tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            if hasattr(tokenizer, "apply_chat_template")
            else task["prompt"]
        )
        inp = tokenizer(prompt_str, return_tensors="pt").to(device)
        p_len = int(inp["input_ids"].shape[1])
        with torch.no_grad():
            seq = model.generate(
                **inp,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                max_new_tokens=max_new_tokens,
                num_return_sequences=group_size,
                pad_token_id=pad_id,
            )
        comp_tokens = seq[:, p_len:]
        comp_mask = (comp_tokens != pad_id).float()
        verdicts: List[int] = []
        aux_scores: List[float] = []
        for k_idx in range(group_size):
            n_tok = max(1, int(comp_mask[k_idx].sum().item()))
            decoded = tokenizer.decode(comp_tokens[k_idx, :n_tok], skip_special_tokens=True)
            verdicts.append(_verify_live_completion(task, decoded, sandbox))
            aux_scores.append(-math.log(float(n_tok)))
        groups.append(
            {
                "task_id": task["task_id"],
                "seq_ids": seq,
                "prompt_len": p_len,
                "comp_mask": comp_mask,
                "verdicts": verdicts,
                "aux_scores": aux_scores,
            }
        )
    return groups


def _evaluate_heldout(
    mode: str,
    model: nn.Module,
    tokenizer: Any,
    heldout_tasks: Sequence[Dict[str, Any]],
    k_eval: int,
    seed: int,
    max_new_tokens: int,
    sandbox: Optional[DeterministicCodeSandbox],
) -> Dict[str, Any]:
    if mode == "smoke-cpu":
        groups = _sample_tiny_groups(model, heldout_tasks, group_size=k_eval, seed=seed, max_new_tokens=max_new_tokens)
    else:
        groups = _sample_live_groups(
            model, tokenizer, heldout_tasks, group_size=k_eval, seed=seed, max_new_tokens=max_new_tokens, temperature=0.8, sandbox=sandbox
        )
    mat_v = np.array([g["verdicts"] for g in groups], dtype=np.float64)
    pass_at_1 = float(mat_v.mean()) if mat_v.size else 0.0
    pass_at_k = float((mat_v.max(axis=1)).mean()) if mat_v.size else 0.0
    with torch.no_grad():
        kls = [
            float(
                compute_completion_logprobs_and_k3_kl(
                    model, g["seq_ids"], g["prompt_len"], g["comp_mask"], with_grad=False
                )[2].item()
            )
            for g in groups
        ]
    return {
        "n_heldout": len(heldout_tasks),
        "k_eval": k_eval,
        "pass_at_1": round(pass_at_1, 4),
        "pass_at_k": round(pass_at_k, 4),
        "heldout_kl_k3_per_tok": round(float(np.mean(kls)) if kls else 0.0, 6),
    }


def _load_live_qwen4_model(
    model_id: str,
    load_in_4bit: bool,
    lora_rank: int,
) -> Tuple[nn.Module, Any]:
    """Load Qwen/Qwen4-35B-A3B with frozen base (incl. MoE experts & PLE table) and attention LoRA."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_cfg = None
    if load_in_4bit:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        quantization_config=quant_cfg,
        device_map="auto",
    )
    if load_in_4bit:
        base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    else:
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=lora_rank,
        lora_alpha=2 * lora_rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    peft_model.config.use_cache = False
    return peft_model, tokenizer


def run_experiment(
    mode: str = "smoke-cpu",
    model_id: str = "Qwen/Qwen4-35B-A3B",
    load_in_4bit: bool = True,
    dataset: str = "builtin",
    steps: int = 4,
    group_size: int = 8,
    prompts_per_step: int = 4,
    lora_rank: int = 4,
    lr: float = 2e-4,
    w_aux: float = 1e-3,
    kl_coef: float = 0.06,
    max_new_tokens: int = 12,
    early_stop_kl: bool = True,
    seed: int = 2026,
    json_out: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute controlled 2-arm PyTorch backprop RLVR ablation from identical initial LoRA state."""
    t_start = time.perf_counter()
    hw_info: Dict[str, Any]
    if mode == "live":
        hw_info = check_cuda_preflight(min_vram_gb=24.0)
        model, tokenizer = _load_live_qwen4_model(model_id, load_in_4bit=load_in_4bit, lora_rank=lora_rank)
        effective_model_name = model_id
    elif mode == "smoke-cpu":
        hw_info = {"cuda_available": False, "device": "cpu"}
        model = TinyLoRACausalLM(vocab_size=64, d_model=48, n_layers=2, rank=lora_rank, seed=seed)
        tokenizer = None
        effective_model_name = "synthetic_tiny_lora_lm"
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    train_tasks, heldout_tasks = load_rlvr_tasks(
        dataset=dataset,
        n_train=max(prompts_per_step, 16),
        n_heldout=12,
    )
    sandbox = DeterministicCodeSandbox(timeout_s=2.0) if dataset == "builtin" and mode == "live" else None

    init_lora_state = snapshot_trainable_state(model)
    n_trainable = sum(p.numel() for p in trainable_lora_parameters(model))
    n_total = sum(p.numel() for p in model.parameters())

    baseline_heldout = _evaluate_heldout(
        mode, model, tokenizer, heldout_tasks, k_eval=min(4, group_size), seed=seed + 10_000, max_new_tokens=max_new_tokens, sandbox=sandbox
    )

    arms = [
        ArmConfig(name="vanilla_grpo", use_dop_grpo=False, use_mixed_filter=False, w_aux=w_aux, kl_coef=0.0, lr=lr),
        ArmConfig(name="dop_grpo_anchored", use_dop_grpo=True, use_mixed_filter=True, w_aux=w_aux, kl_coef=kl_coef, lr=lr),
    ]

    arm_reports: Dict[str, Any] = {}
    for cfg in arms:
        load_trainable_state(model, init_lora_state)
        optimizer = torch.optim.AdamW(trainable_lora_parameters(model), lr=cfg.lr, weight_decay=0.0)
        step_logs: List[Dict[str, Any]] = []
        stopped_early = False

        for step_idx in range(steps):
            batch_tasks = [
                train_tasks[(step_idx * prompts_per_step + j) % len(train_tasks)]
                for j in range(prompts_per_step)
            ]
            step_seed = seed + 100 * step_idx
            if mode == "smoke-cpu":
                groups = _sample_tiny_groups(
                    model, batch_tasks, group_size=group_size, seed=step_seed, max_new_tokens=max_new_tokens
                )
            else:
                groups = _sample_live_groups(
                    model, tokenizer, batch_tasks, group_size=group_size, seed=step_seed, max_new_tokens=max_new_tokens, temperature=0.9, sandbox=sandbox
                )

            v_mat = np.array([g["verdicts"] for g in groups], dtype=np.float64)
            sums = v_mat.sum(axis=1)
            q_hom = float(np.mean((sums == 0.0) | (sums == float(group_size))))
            train_pass_1 = float(v_mat.mean())

            model.train()
            optimizer.zero_grad(set_to_none=True)
            grad_stats = accumulate_group_gradients(model, groups, cfg, scale_denom=len(groups))
            grad_norm_clipped = float(
                torch.nn.utils.clip_grad_norm_(trainable_lora_parameters(model), max_norm=1.0).item()
            )
            optimizer.step()

            kl_breached = bool(grad_stats["kl_k3_per_tok"] > cfg.kl_guard_ceiling)
            step_logs.append(
                {
                    "step": step_idx,
                    "train_pass_at_1": round(train_pass_1, 4),
                    "q_hom": round(q_hom, 4),
                    "mixed_prompt_frac": round(grad_stats["mixed_prompt_frac"], 4),
                    "active_prompts": int(grad_stats["active_prompts"]),
                    "kl_k3_per_tok": round(grad_stats["kl_k3_per_tok"], 6),
                    "grad_norm_pre_clip": round(grad_stats["grad_norm_pre_clip"], 6),
                    "grad_norm": round(grad_norm_clipped, 6),
                    "kl_ceiling_breached": kl_breached,
                }
            )
            if early_stop_kl and cfg.kl_coef > 0.0 and kl_breached:
                stopped_early = True
                break

        after_heldout = _evaluate_heldout(
            mode, model, tokenizer, heldout_tasks, k_eval=min(4, group_size), seed=seed + 10_000, max_new_tokens=max_new_tokens, sandbox=sandbox
        )
        arm_reports[cfg.name] = {
            "config": asdict(cfg),
            "steps_executed": len(step_logs),
            "stopped_early_on_kl_guard": stopped_early,
            "step_logs": step_logs,
            "final_train_pass_at_1": step_logs[-1]["train_pass_at_1"] if step_logs else 0.0,
            "final_kl_k3_per_tok": step_logs[-1]["kl_k3_per_tok"] if step_logs else 0.0,
            "heldout_before": baseline_heldout,
            "heldout_after": after_heldout,
            "heldout_delta_pass1": round(after_heldout["pass_at_1"] - baseline_heldout["pass_at_1"], 4),
        }

    summary = {
        "mode": mode,
        "model": effective_model_name,
        "dataset": dataset,
        "hardware": hw_info,
        "n_trainable_lora_params": int(n_trainable),
        "n_total_params": int(n_total),
        "wall_s": round(time.perf_counter() - t_start, 3),
        "arms": arm_reports,
    }
    if json_out:
        out_p = Path(json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="2-arm backprop QLoRA RLVR harness for Qwen4-35B-A3B.")
    parser.add_argument("--mode", choices=["smoke-cpu", "live"], default="smoke-cpu")
    parser.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--dataset", choices=["builtin", "math500"], default="builtin")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--prompts-per-step", type=int, default=4)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--w-aux", type=float, default=1e-3)
    parser.add_argument("--kl-coef", type=float, default=0.06)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--no-early-stop-kl", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--json-out", default="audit/qwen4_gradient_rlvr_results.json")
    args = parser.parse_args(argv)

    max_toks = 12 if args.mode == "smoke-cpu" and args.max_new_tokens == 512 else args.max_new_tokens
    rank = 4 if args.mode == "smoke-cpu" and args.lora_rank == 8 else args.lora_rank
    summary = run_experiment(
        mode=args.mode,
        model_id=args.model,
        load_in_4bit=args.load_in_4bit,
        dataset=args.dataset,
        steps=args.steps,
        group_size=args.group_size,
        prompts_per_step=args.prompts_per_step,
        lora_rank=rank,
        lr=args.lr,
        w_aux=args.w_aux,
        kl_coef=args.kl_coef,
        max_new_tokens=max_toks,
        early_stop_kl=not args.no_early_stop_kl,
        seed=args.seed,
        json_out=args.json_out,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
