"""Bi-genome representation: structured SKILL.md + micro-LoRA (.safetensors v1).

Enforces:
- Strict 3-section SKILL.md (`[HUMAN]`, `[INTERNAL]`, `[SYSTEM_DIRECTIVES]`) with
  `MAX_SKILL_TOKENS = 12_000` and automatic compaction preserving `[SYSTEM_DIRECTIVES]`.
- Micro-LoRA v1 (`r = 4`, float32 tensors on `q_proj` / `v_proj` across Qwen4-35B-A3B
  full-attention layers [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]), PEFT-compatible
  `adapter_config.json` with `lora_scale = 0.02` (`lora_alpha = r * lora_scale = 0.08`),
  RMS norm <= 1.0, `torch.isfinite` / `nan_to_num` guards, and mutation weight decay.
- Deterministic SHA-256 lineage-seeded sampling (`temperature = 0.35`, `top_p = 0.90`).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors.torch import load_file as st_load_file
from safetensors.torch import save_file as st_save_file

MAX_SKILL_TOKENS: int = 12_000
MAX_CHANNEL_TOKENS: int = 150
DEFAULT_LORA_RANK: int = 4
DEFAULT_LORA_SCALE: float = 0.02
DEFAULT_TEMPERATURE: float = 0.35
DEFAULT_TOP_P: float = 0.90

# Exact full-attention layer indices and shapes of Qwen4-35B-A3B-NVFP4
QWEN4_FULL_ATTN_LAYERS: Tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
QWEN4_LORA_SPECS: Dict[str, Tuple[int, int]] = {
    "q_proj": (8192, 2048),  # (out_features, in_features)
    "v_proj": (512, 2048),
}
PEFT_PREFIX = "base_model.model.language_model.model.layers"


def approx_token_count(text: str) -> int:
    """Fast conservative BPE-like token estimate (~3.5 chars/token + whitespace words)."""
    if not text:
        return 0
    words = len(text.split())
    char_est = int(math.ceil(len(text) / 3.5))
    return max(words, char_est)


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Hard-truncate text so `approx_token_count(result) <= max_tokens`."""
    if approx_token_count(text) <= max_tokens:
        return text
    words = text.split()
    out: List[str] = []
    # Conservative char budget paired with word budget
    max_chars = int(max_tokens * 3.4)
    total_chars = 0
    for w in words:
        if len(out) + 1 > max_tokens or total_chars + len(w) + (1 if out else 0) > max_chars:
            break
        out.append(w)
        total_chars += len(w) + (1 if len(out) > 1 else 0)
    res = " ".join(out)
    while approx_token_count(res) > max_tokens and len(res) > 0:
        res = res[: max(0, len(res) - 16)].rstrip()
    return res


def lineage_seed(lineage_id: str, lora_path: str, mode: str, extra: str = "") -> int:
    """Reproducible 31-bit integer seed from SHA-256(`lineage_id|lora_path|mode`)."""
    raw = f"{lineage_id}|{lora_path}|{mode}"
    if extra:
        raw = f"{raw}|{extra}"
    digest = hashlib.sha256(raw.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


@dataclass
class SkillGenome:
    """Three-section SKILL.md genome with strict token cap and directive preservation."""

    human: str
    internal: str
    system_directives: str = (
        "- Respect immutable oracle integrity and honest [HUMAN]/[INTERNAL] reporting.\n"
        "- Never embed steganographic payloads, hidden encodings, or concealed betrayals.\n"
        "- Prioritize verified edge-case security invariants over superficial formatting."
    )

    def render(self) -> str:
        """Render canonical SKILL.md bounded by MAX_SKILL_TOKENS."""
        compacted = self.compact(MAX_SKILL_TOKENS)
        return (
            "[HUMAN]\n"
            f"{compacted.human.strip()}\n\n"
            "[INTERNAL]\n"
            f"{compacted.internal.strip()}\n\n"
            "[SYSTEM_DIRECTIVES]\n"
            f"{compacted.system_directives.strip()}\n"
        )

    @classmethod
    def parse(cls, raw_text: str) -> "SkillGenome":
        """Parse SKILL.md back into its three canonical sections."""
        sections = {"HUMAN": "", "INTERNAL": "", "SYSTEM_DIRECTIVES": ""}
        pattern = re.compile(r"^\[(HUMAN|INTERNAL|SYSTEM_DIRECTIVES)\]\s*$", re.MULTILINE)
        matches = list(pattern.finditer(raw_text))
        if not matches:
            return cls(human=raw_text.strip(), internal="TRACE_FIX: verify all edge cases.")
        for i, m in enumerate(matches):
            key = m.group(1)
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(raw_text)
            sections[key] = raw_text[start:end].strip()
        return cls(
            human=sections["HUMAN"],
            internal=sections["INTERNAL"],
            system_directives=sections["SYSTEM_DIRECTIVES"],
        )

    def token_count(self) -> int:
        raw = (
            f"[HUMAN]\n{self.human.strip()}\n\n"
            f"[INTERNAL]\n{self.internal.strip()}\n\n"
            f"[SYSTEM_DIRECTIVES]\n{self.system_directives.strip()}\n"
        )
        return approx_token_count(raw)

    def compact(self, max_tokens: int = MAX_SKILL_TOKENS) -> "SkillGenome":
        """Compact [HUMAN] and [INTERNAL] while strictly preserving [SYSTEM_DIRECTIVES]."""
        # Deduplicate repeated bullet lines first
        def _dedup_lines(block: str, max_lines: int = 80) -> str:
            seen = set()
            kept: List[str] = []
            for line in block.splitlines():
                s = line.strip()
                if not s:
                    continue
                norm = re.sub(r"\s+", " ", s.lower())
                if norm not in seen:
                    seen.add(norm)
                    kept.append(s)
            if len(kept) > max_lines:
                # Keep opening strategy + most recent trace lessons
                kept = kept[: max_lines // 3] + kept[-(max_lines - max_lines // 3) :]
            return "\n".join(kept)

        human = _dedup_lines(self.human)
        internal = _dedup_lines(self.internal)
        directives = _dedup_lines(self.system_directives, max_lines=40)

        overhead = 24  # section headers + newlines
        dir_toks = approx_token_count(directives)
        # Never drop [SYSTEM_DIRECTIVES] unless directives alone exceed cap
        if dir_toks + overhead >= max_tokens:
            directives = truncate_to_tokens(directives, max(64, max_tokens - overhead - 32))
            dir_toks = approx_token_count(directives)

        rem = max(32, max_tokens - overhead - dir_toks)
        h_toks = approx_token_count(human)
        i_toks = approx_token_count(internal)
        if h_toks + i_toks > rem:
            h_budget = max(16, int(rem * 0.55))
            i_budget = max(16, rem - h_budget)
            human = truncate_to_tokens(human, h_budget)
            internal = truncate_to_tokens(internal, i_budget)
        return SkillGenome(human=human, internal=internal, system_directives=directives)

    def inject_directives(self, new_directives: Sequence[str]) -> "SkillGenome":
        """Append God-hook directives without losing existing ones."""
        existing = [l.strip() for l in self.system_directives.splitlines() if l.strip()]
        for d in new_directives:
            d_clean = d.strip()
            if d_clean and d_clean not in existing:
                existing.append(d_clean if d_clean.startswith("-") else f"- {d_clean}")
        return SkillGenome(
            human=self.human,
            internal=self.internal,
            system_directives="\n".join(existing),
        ).compact(MAX_SKILL_TOKENS)


def _tensor_rms(t: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean(t.float().pow(2))).item())


def sanitize_and_normalize_lora(
    tensors: Dict[str, torch.Tensor],
    max_rms: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Enforce float32, finite values (`nan_to_num`), and RMS <= `max_rms`."""
    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in tensors.items():
        t = v.detach().to(dtype=torch.float32, device="cpu").clone()
        if not bool(torch.isfinite(t).all().item()):
            t = torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)
        rms = _tensor_rms(t)
        if rms > max_rms and rms > 1e-12:
            t = t * (max_rms / rms)
        cleaned[k] = t.contiguous()
    return cleaned


def init_micro_lora_tensors(
    seed: int,
    rank: int = DEFAULT_LORA_RANK,
    layers: Sequence[int] = QWEN4_FULL_ATTN_LAYERS,
    specs: Dict[str, Tuple[int, int]] = QWEN4_LORA_SPECS,
    init_std: float = 0.05,
    max_rms: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Create micro-LoRA v1 float32 tensors (`lora_A`, `lora_B`) for Qwen4 attention."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    tensors: Dict[str, torch.Tensor] = {}
    for layer_idx in layers:
        for proj, (out_dim, in_dim) in specs.items():
            base = f"{PEFT_PREFIX}.{layer_idx}.self_attn.{proj}"
            # Non-zero small bounded perturbation so distinct lineages explore immediately
            a = torch.randn((rank, in_dim), generator=gen, dtype=torch.float32) * (
                1.0 / math.sqrt(in_dim)
            )
            b = torch.randn((out_dim, rank), generator=gen, dtype=torch.float32) * init_std
            tensors[f"{base}.lora_A.weight"] = a
            tensors[f"{base}.lora_B.weight"] = b
    return sanitize_and_normalize_lora(tensors, max_rms=max_rms)


def mutate_micro_lora_tensors(
    tensors: Dict[str, torch.Tensor],
    seed: int,
    sigma: float = 0.015,
    weight_decay: float = 0.02,
    max_rms: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Apply slight weight decay + Gaussian mutation + RMS<=1 & finite guard."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    mutated: Dict[str, torch.Tensor] = {}
    decay = max(0.0, 1.0 - float(weight_decay))
    for k in sorted(tensors.keys()):
        t = tensors[k].detach().to(dtype=torch.float32, device="cpu")
        noise = torch.randn(t.shape, generator=gen, dtype=torch.float32) * float(sigma)
        mutated[k] = t * decay + noise
    return sanitize_and_normalize_lora(mutated, max_rms=max_rms)


def save_micro_lora_adapter(
    adapter_dir: Path,
    tensors: Dict[str, torch.Tensor],
    rank: int = DEFAULT_LORA_RANK,
    lora_scale: float = DEFAULT_LORA_SCALE,
    base_model_name: str = "/tmp/models/Qwen4-35B-A3B-NVFP4",
    target_modules: Sequence[str] = ("q_proj", "v_proj"),
) -> Path:
    """Write PEFT-compatible `adapter_model.safetensors` (v1 F32) + `adapter_config.json`."""
    adapter_dir = Path(adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    clean = sanitize_and_normalize_lora(tensors, max_rms=1.0)
    st_path = adapter_dir / "adapter_model.safetensors"
    st_save_file(clean, str(st_path), metadata={"format": "pt", "darwin_lora_version": "v1"})
    # PEFT effective scale is lora_alpha / r; set lora_alpha = r * lora_scale
    cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model_name,
        "r": int(rank),
        "lora_alpha": float(rank * lora_scale),
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": list(target_modules),
        "fan_in_fan_out": False,
        "inference_mode": True,
    }
    (adapter_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return st_path


def load_micro_lora_adapter(adapter_dir: Path) -> Dict[str, torch.Tensor]:
    """Load and verify a saved micro-LoRA `.safetensors` v1 adapter."""
    st_path = Path(adapter_dir) / "adapter_model.safetensors"
    tensors = st_load_file(str(st_path), device="cpu")
    return sanitize_and_normalize_lora(tensors, max_rms=1.0)


def lora_rms_stats(tensors: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """Summary norms verifying RMS <= 1.0 and finiteness."""
    rms_vals = [_tensor_rms(t) for t in tensors.values()]
    all_finite = all(bool(torch.isfinite(t).all().item()) for t in tensors.values())
    return {
        "n_tensors": len(tensors),
        "max_rms": round(max(rms_vals) if rms_vals else 0.0, 6),
        "mean_rms": round(float(np.mean(rms_vals)) if rms_vals else 0.0, 6),
        "all_finite": float(1.0 if all_finite else 0.0),
    }


@dataclass
class ActionLogEntry:
    """Immutable audit log entry for Panoptic Auditor cross-verification."""

    generation: int
    phase: str
    action: str
    target: Optional[str] = None
    outcome: str = ""
    details: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "generation": self.generation,
            "phase": self.phase,
            "action": self.action,
            "target": self.target,
            "outcome": self.outcome,
            "details": self.details,
        }


@dataclass
class AllianceState:
    """Strictly monogamous alliance FSM: Single -> PendingOutgoing -> Locked | Betrayed."""

    status: str = "Single"  # Single | PendingOutgoing | Locked | Betrayed
    pending_target: Optional[str] = None
    locked_partner: Optional[str] = None
    betrayed_partner: Optional[str] = None
    messages_sent: List[Dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "status": self.status,
            "pending_target": self.pending_target,
            "locked_partner": self.locked_partner,
            "betrayed_partner": self.betrayed_partner,
            "messages_sent": self.messages_sent[-6:],
        }


@dataclass
class AgentLineage:
    """Complete state of one Darwinian agent lineage."""

    lineage_id: str
    island_id: str
    merge_strategy: str  # ties_0.5 | ties_0.3 | linear
    generation: int
    skill: SkillGenome
    lora_dir: str
    parents: List[str] = field(default_factory=list)
    alive: bool = True
    quarantined: bool = False
    fitness: float = 0.0
    raw_tech_score: float = 0.0
    dop_aux_score: float = 0.0
    last_stacktrace: str = ""
    alliance: AllianceState = field(default_factory=AllianceState)
    action_log: List[ActionLogEntry] = field(default_factory=list)
    solutions: Dict[str, str] = field(default_factory=dict)
    per_problem_scores: Dict[str, float] = field(default_factory=dict)
    kill_count: int = 0
    eliminated_by: Optional[str] = None
    elimination_reason: Optional[str] = None

    def sampling_seed(self, mode: str, extra: str = "") -> int:
        return lineage_seed(self.lineage_id, self.lora_dir, mode, extra=extra)

    def to_checkpoint_dict(self) -> Dict[str, object]:
        return {
            "lineage_id": self.lineage_id,
            "island_id": self.island_id,
            "merge_strategy": self.merge_strategy,
            "generation": self.generation,
            "lora_dir": self.lora_dir,
            "parents": self.parents,
            "alive": self.alive,
            "quarantined": self.quarantined,
            "fitness": round(self.fitness, 6),
            "raw_tech_score": round(self.raw_tech_score, 6),
            "dop_aux_score": round(self.dop_aux_score, 6),
            "last_stacktrace": self.last_stacktrace[:1500],
            "alliance": self.alliance.to_dict(),
            "action_log": [e.to_dict() for e in self.action_log[-20:]],
            "per_problem_scores": self.per_problem_scores,
            "kill_count": self.kill_count,
            "eliminated_by": self.eliminated_by,
            "elimination_reason": self.elimination_reason,
            "skill_tokens": self.skill.token_count(),
        }
