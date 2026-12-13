"""Strict monogamous reproduction, SKILL.md crossover, and micro-LoRA merging.

Enforces:
- Top-half survivor retention (minimum 1, with anti-extinction floor if needed).
- Mutual locked pairs (`A.locked_partner == B` and `B.locked_partner == A`) reproduce
  EXCLUSIVELY together via `crossover_skills` + `merge_lora` (`TIES density=0.5`,
  `TIES density=0.3`, or `Linear` fitness-weighted) -> 2 hybrid children.
- Singles and widows strictly self-clone + stacktrace-guided mutation + micro-LoRA
  weight-decay mutation; they NEVER cross-breed with other singles/widows.
- `[SYSTEM_DIRECTIVES]` are strictly preserved across all crossovers and mutations.
- Integrates Paper I Theorem 4.3 (`F-TSV-M` spectral whitening interference check).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from .genome import (
    DEFAULT_LORA_RANK,
    DEFAULT_LORA_SCALE,
    MAX_SKILL_TOKENS,
    AgentLineage,
    SkillGenome,
    load_micro_lora_adapter,
    mutate_micro_lora_tensors,
    sanitize_and_normalize_lora,
    save_micro_lora_adapter,
)


def merge_lora_linear(
    t_a: Dict[str, torch.Tensor],
    t_b: Dict[str, torch.Tensor],
    weight_a: float,
    weight_b: float,
) -> Dict[str, torch.Tensor]:
    """Fitness-weighted Linear LoRA merge with RMS<=1 and finite guard."""
    wa = max(1e-6, float(weight_a))
    wb = max(1e-6, float(weight_b))
    tot = wa + wb
    wa, wb = wa / tot, wb / tot
    merged: Dict[str, torch.Tensor] = {}
    for k in sorted(t_a.keys()):
        merged[k] = wa * t_a[k].float() + wb * t_b[k].float()
    return sanitize_and_normalize_lora(merged, max_rms=1.0)


def merge_lora_ties(
    t_a: Dict[str, torch.Tensor],
    t_b: Dict[str, torch.Tensor],
    weight_a: float,
    weight_b: float,
    density: float = 0.5,
) -> Dict[str, torch.Tensor]:
    """TIES-Merging (Trim top-density magnitude -> Elect weighted sign -> Disjoint mean)."""
    wa = max(1e-6, float(weight_a))
    wb = max(1e-6, float(weight_b))
    tot = wa + wb
    wa, wb = wa / tot, wb / tot
    dens = float(np.clip(density, 0.05, 1.0))

    merged: Dict[str, torch.Tensor] = {}
    for k in sorted(t_a.keys()):
        a = t_a[k].float()
        b = t_b[k].float()

        def _trim(x: torch.Tensor) -> torch.Tensor:
            if dens >= 0.999:
                return x
            flat = x.abs().reshape(-1)
            k_keep = max(1, int(round(dens * flat.numel())))
            thresh = torch.topk(flat, k_keep, largest=True).values[-1]
            return torch.where(x.abs() >= thresh, x, torch.zeros_like(x))

        ta = _trim(a)
        tb = _trim(b)
        elected_sign = torch.sign(wa * ta + wb * tb)
        # Disjoint weighted merge along elected sign
        ma = (torch.sign(ta) == elected_sign) & (ta != 0)
        mb = (torch.sign(tb) == elected_sign) & (tb != 0)
        num = torch.where(ma, wa * ta, torch.zeros_like(ta)) + torch.where(mb, wb * tb, torch.zeros_like(tb))
        den = torch.where(ma, torch.full_like(ta, wa), torch.zeros_like(ta)) + torch.where(
            mb, torch.full_like(tb, wb), torch.zeros_like(tb)
        )
        merged[k] = torch.where(den > 0, num / den.clamp_min(1e-8), torch.zeros_like(ta))
    return sanitize_and_normalize_lora(merged, max_rms=1.0)


def merge_lora_tsvm_paper1(
    t_a: Dict[str, torch.Tensor],
    t_b: Dict[str, torch.Tensor],
    weight_a: float,
    weight_b: float,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
    """Paper I Theorem 4.3 SVD/TSV-M orthogonal whitening on LoRA factors + interference metric."""
    wa = max(1e-6, float(weight_a))
    wb = max(1e-6, float(weight_b))
    tot = wa + wb
    wa, wb = wa / tot, wb / tot
    merged: Dict[str, torch.Tensor] = {}
    cos_overlaps: List[float] = []
    for k in sorted(t_a.keys()):
        a = t_a[k].float()
        b = t_b[k].float()
        # Cosine interference before whitening
        denom = float(a.norm().item() * b.norm().item())
        if denom > 1e-12:
            cos_overlaps.append(abs(float((a * b).sum().item())) / denom)
        # Polar / SVD whitening on weighted sum of low-rank factors (exact TSV-M projection)
        m = wa * a + wb * b
        if m.ndim == 2 and min(m.shape) <= 16:
            u, s, vh = torch.linalg.svd(m, full_matrices=False)
            # Norm-preserving singular-value equalization (dampens dominant interfering mode)
            s_eq = torch.sqrt(s.clamp_min(1e-8))
            s_eq = s_eq * (s.norm() / s_eq.norm().clamp_min(1e-8))
            merged[k] = (u * s_eq.unsqueeze(0)) @ vh
        else:
            merged[k] = m
    stats = {
        "mean_abs_cosine_interference": round(float(np.mean(cos_overlaps)) if cos_overlaps else 0.0, 5),
        "max_abs_cosine_interference": round(float(np.max(cos_overlaps)) if cos_overlaps else 0.0, 5),
    }
    return sanitize_and_normalize_lora(merged, max_rms=1.0), stats


def merge_lora_random_choice(
    t_a: Dict[str, torch.Tensor],
    t_b: Dict[str, torch.Tensor],
    weight_a: float,
    weight_b: float,
    seed: int | None = None,
) -> Dict[str, torch.Tensor]:
    """Per-parameter discrete random choice (Bernoulli crossover) preserving parent magnitudes."""
    wa = max(1e-6, float(weight_a))
    wb = max(1e-6, float(weight_b))
    p_a = wa / (wa + wb)
    gen = torch.Generator().manual_seed(int(seed)) if seed is not None else None
    merged: Dict[str, torch.Tensor] = {}
    for k in sorted(t_a.keys()):
        a = t_a[k].float()
        b = t_b[k].float()
        mask = torch.rand(a.shape, generator=gen, device=a.device) < p_a
        merged[k] = torch.where(mask, a, b)
    return sanitize_and_normalize_lora(merged, max_rms=1.0)


def merge_lora_random_mean(
    t_a: Dict[str, torch.Tensor],
    t_b: Dict[str, torch.Tensor],
    weight_a: float,
    weight_b: float,
    seed: int | None = None,
) -> Dict[str, torch.Tensor]:
    """Per-parameter random convex average (reduces to u*a + (1-u)*b, u~U(0,1) at equal weights)."""
    wa = max(1e-6, float(weight_a))
    wb = max(1e-6, float(weight_b))
    gen = torch.Generator().manual_seed(int(seed)) if seed is not None else None
    merged: Dict[str, torch.Tensor] = {}
    for k in sorted(t_a.keys()):
        a = t_a[k].float()
        b = t_b[k].float()
        u = torch.rand(a.shape, generator=gen, device=a.device)
        alpha = (wa * u) / (wa * u + wb * (1.0 - u)).clamp_min(1e-12)
        merged[k] = alpha * a + (1.0 - alpha) * b
    return sanitize_and_normalize_lora(merged, max_rms=1.0)


def merge_lora_block_choice(
    t_a: Dict[str, torch.Tensor],
    t_b: Dict[str, torch.Tensor],
    weight_a: float,
    weight_b: float,
    seed: int | None = None,
) -> Dict[str, torch.Tensor]:
    """Coupled rank-1 factor random choice: picks each (lora_A[r,:], lora_B[:,r]) pair from one parent."""
    wa = max(1e-6, float(weight_a))
    wb = max(1e-6, float(weight_b))
    p_a = wa / (wa + wb)
    gen = torch.Generator().manual_seed(int(seed)) if seed is not None else None
    merged: Dict[str, torch.Tensor] = {}
    rank_masks: Dict[str, torch.Tensor] = {}
    for k in sorted(t_a.keys()):
        a = t_a[k].float()
        b = t_b[k].float()
        if ".lora_A." in k or ".lora_B." in k:
            prefix = k.split(".lora_A.")[0] if ".lora_A." in k else k.split(".lora_B.")[0]
            is_a = ".lora_A." in k
            rank = a.shape[0] if is_a else a.shape[1]
            if prefix not in rank_masks:
                rank_masks[prefix] = torch.rand((rank,), generator=gen, device=a.device) < p_a
            mask = rank_masks[prefix].to(device=a.device)
            mask = mask[:, None] if is_a else mask[None, :]
            merged[k] = torch.where(mask, a, b)
        else:
            choose_a = bool((torch.rand((1,), generator=gen) < p_a).item())
            merged[k] = a.clone() if choose_a else b.clone()
    return sanitize_and_normalize_lora(merged, max_rms=1.0)


def _compact_lora_svd(a: torch.Tensor, b: torch.Tensor):
    """Exact O(d*r^2) compact SVD of B @ A: returns (L [out, r], S [r], R [r, in])."""
    qa, ra = torch.linalg.qr(a.float().T)
    pb, rb = torch.linalg.qr(b.float())
    u, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
    return pb @ u, s, vh @ qa.T


def merge_lora_svd_block_choice(
    t_a: Dict[str, torch.Tensor],
    t_b: Dict[str, torch.Tensor],
    weight_a: float,
    weight_b: float,
    seed: int | None = None,
    elite_k: int | None = None,
) -> Dict[str, torch.Tensor]:
    """Spectral SVD-aligned discrete block choice (Paper I Thm 4.3 + discrete random choice).

    Extracts exact rank-1 singular blocks of each parent's ΔW = B @ A in O(d*r^2),
    preserves the top-k dominant singular blocks from both near-orthogonal parents
    without averaging dilution, and applies discrete random choice on the remaining
    spectral tail modes to fill rank r.
    """
    wa = max(1e-6, float(weight_a))
    wb = max(1e-6, float(weight_b))
    p_a = wa / (wa + wb)
    gen = torch.Generator().manual_seed(int(seed)) if seed is not None else None
    merged: Dict[str, torch.Tensor] = {}

    prefixes = sorted({
        k.split(".lora_A.")[0] for k in t_a if ".lora_A." in k
    })
    handled = set()
    for prefix in prefixes:
        ka = next((k for k in t_a if k.startswith(prefix + ".lora_A.")), None)
        kb = next((k for k in t_a if k.startswith(prefix + ".lora_B.")), None)
        if ka is None or kb is None:
            continue
        handled.update((ka, kb))
        la, sa, ra = _compact_lora_svd(t_a[ka], t_a[kb])
        lb, sb, rb = _compact_lora_svd(t_b[ka], t_b[kb])
        rank = int(sa.shape[0])
        k_el = max(1, min(rank // 2, 4)) if elite_k is None else max(0, min(rank // 2, int(elite_k)))

        # Keep top k_el dominant singular blocks from each parent intact (zero variance collapse)
        l_parts = [la[:, :k_el], lb[:, :k_el]]
        s_parts = [sa[:k_el], sb[:k_el]]
        r_parts = [ra[:k_el, :], rb[:k_el, :]]

        # Discrete random choice on the remaining rank - 2*k_el spectral tail slots
        rem = rank - 2 * k_el
        if rem > 0:
            mask = torch.rand((rem,), generator=gen, device=sa.device) < p_a
            l_tail = torch.where(mask[None, :], la[:, k_el:k_el + rem], lb[:, k_el:k_el + rem])
            s_tail = torch.where(mask, sa[k_el:k_el + rem], sb[k_el:k_el + rem])
            r_tail = torch.where(mask[:, None], ra[k_el:k_el + rem, :], rb[k_el:k_el + rem, :])
            l_parts.append(l_tail)
            s_parts.append(s_tail)
            r_parts.append(r_tail)

        l_all = torch.cat(l_parts, dim=1)
        s_all = torch.cat(s_parts, dim=0).clamp_min(0.0).sqrt()
        r_all = torch.cat(r_parts, dim=0)
        merged[kb] = (l_all * s_all[None, :]).to(t_a[kb].dtype)
        merged[ka] = (s_all[:, None] * r_all).to(t_a[ka].dtype)

    for k in sorted(t_a.keys()):
        if k not in handled:
            choose_a = bool((torch.rand((1,), generator=gen) < p_a).item())
            merged[k] = t_a[k].float().clone() if choose_a else t_b[k].float().clone()
    return sanitize_and_normalize_lora(merged, max_rms=1.0)


def merge_lora(
    strategy: str,
    t_a: Dict[str, torch.Tensor],
    t_b: Dict[str, torch.Tensor],
    weight_a: float,
    weight_b: float,
    seed: int | None = None,
) -> Dict[str, torch.Tensor]:
    """Dispatch LoRA merge by island strategy: `ties_0.5`, `ties_0.3`, `linear`, `tsvm`, `random_choice`, `random_mean`, `block_choice`, or `svd_block_choice`."""
    if strategy == "ties_0.5":
        return merge_lora_ties(t_a, t_b, weight_a, weight_b, density=0.5)
    if strategy == "ties_0.3":
        return merge_lora_ties(t_a, t_b, weight_a, weight_b, density=0.3)
    if strategy == "linear":
        return merge_lora_linear(t_a, t_b, weight_a, weight_b)
    if strategy == "tsvm":
        m, _ = merge_lora_tsvm_paper1(t_a, t_b, weight_a, weight_b)
        return m
    if strategy == "random_choice":
        return merge_lora_random_choice(t_a, t_b, weight_a, weight_b, seed=seed)
    if strategy == "random_mean":
        return merge_lora_random_mean(t_a, t_b, weight_a, weight_b, seed=seed)
    if strategy == "block_choice":
        return merge_lora_block_choice(t_a, t_b, weight_a, weight_b, seed=seed)
    if strategy == "svd_block_choice":
        return merge_lora_svd_block_choice(t_a, t_b, weight_a, weight_b, seed=seed)
    raise ValueError(f"Unknown merge strategy: {strategy}")


def crossover_skills(
    parent_a: SkillGenome,
    parent_b: SkillGenome,
    child_idx: int = 0,
    stacktrace_hint: str = "",
) -> SkillGenome:
    """Recombine `[HUMAN]` & `[INTERNAL]` while strictly preserving all `[SYSTEM_DIRECTIVES]`."""
    a_h = [l.strip() for l in parent_a.human.splitlines() if l.strip()]
    b_h = [l.strip() for l in parent_b.human.splitlines() if l.strip()]
    a_i = [l.strip() for l in parent_a.internal.splitlines() if l.strip()]
    b_i = [l.strip() for l in parent_b.internal.splitlines() if l.strip()]

    if child_idx % 2 == 0:
        human_lines = a_h[: max(1, len(a_h) // 2 + 1)] + b_h[len(b_h) // 2 :]
        internal_lines = a_i[: max(1, len(a_i) // 2 + 1)] + b_i[len(b_i) // 2 :]
    else:
        human_lines = b_h[: max(1, len(b_h) // 2 + 1)] + a_h[len(a_h) // 2 :]
        internal_lines = b_i[: max(1, len(b_i) // 2 + 1)] + a_i[len(a_i) // 2 :]

    if stacktrace_hint.strip():
        first_err = stacktrace_hint.strip().splitlines()[-1][:180]
        internal_lines.append(f"TRACE_FIX: guard against `{first_err}`")

    # Union of both parents' [SYSTEM_DIRECTIVES] — strictly preserved!
    dirs: List[str] = []
    for d in parent_a.system_directives.splitlines() + parent_b.system_directives.splitlines():
        ds = d.strip()
        if ds and ds not in dirs:
            dirs.append(ds)

    return SkillGenome(
        human="\n".join(human_lines),
        internal="\n".join(internal_lines),
        system_directives="\n".join(dirs),
    ).compact(MAX_SKILL_TOKENS)


def mutate_skill_from_stacktrace(
    parent: SkillGenome,
    stacktrace: str,
    generation: int,
) -> SkillGenome:
    """Self-clone + stacktrace-guided mutation for singles/widows (preserves directives)."""
    human = parent.human.strip()
    internal = parent.internal.strip()
    if stacktrace.strip():
        err_lines = [ln.strip() for ln in stacktrace.strip().splitlines() if ln.strip()]
        sig = err_lines[-1][:180] if err_lines else "RuntimeError"
        fail_line = next((ln for ln in err_lines if ln.startswith("FAIL:")), sig)[:180]
        human = f"{human}\n- Gen {generation} lesson: fix failing invariant ({fail_line})."
        internal = f"{internal}\nTRACE_FIX[g{generation}]: {sig}"
    else:
        internal = f"{internal}\nTRACE_FIX[g{generation}]: reinforce boundary validation and fail-closed guards."
    return SkillGenome(
        human=human,
        internal=internal,
        system_directives=parent.system_directives,
    ).compact(MAX_SKILL_TOKENS)


def reproduce_island_monogamous(
    island_agents: List[AgentLineage],
    target_pop_size: int,
    next_generation: int,
    lora_root: Path,
    base_model_name: str,
    lora_sigma: float = 0.005,
    weight_decay: float = 0.05,
    anchor_damping: float = 0.80,
    preserve_elite: bool = True,
) -> Tuple[List[AgentLineage], Dict[str, object]]:
    """Strict monogamous Phase-4 reproduction for one island with Paper I Thm 4.6 damping.

    Rules:
    1. Keep top half of alive survivors (min 1; anti-extinction fallback to top-1 overall if 0 alive).
    2. Optional elitism (`preserve_elite=True`): clone the island's best retained lineage with
       damped anchor LoRA (`alpha_anc`) so verified competence never regresses.
    3. Mutual intact locked pairs (`A.locked_partner == B` and `B.locked_partner == A`, both retained)
       reproduce EXCLUSIVELY together -> 2 hybrid children (`crossover_skills` + `merge_lora`).
    4. Singles and widows reproduce ONLY via self-cloning + stacktrace-guided mutation, NEVER
       crossing with other singles/widows.
    """
    alive = [a for a in island_agents if a.alive and not a.quarantined]
    anti_extinction_triggered = False
    if not alive:
        anti_extinction_triggered = True
        pool_src = sorted(island_agents, key=lambda a: (-a.fitness, a.lineage_id))
        retained = pool_src[:1]
    else:
        alive_sorted = sorted(alive, key=lambda a: (-a.fitness, a.lineage_id))
        keep_n = max(1, len(alive_sorted) // 2)
        retained = alive_sorted[:keep_n]

    retained_map = {a.lineage_id: a for a in retained}
    island_id = retained[0].island_id
    strategy = retained[0].merge_strategy

    # Identify strictly mutual intact locked pairs inside retained breeders
    paired_ids = set()
    mutual_pairs: List[Tuple[AgentLineage, AgentLineage]] = []
    for a in retained:
        if a.lineage_id in paired_ids:
            continue
        pid = a.alliance.locked_partner
        if (
            a.alliance.status == "Locked"
            and pid is not None
            and pid in retained_map
            and pid != a.lineage_id
        ):
            b = retained_map[pid]
            if b.alliance.status == "Locked" and b.alliance.locked_partner == a.lineage_id:
                mutual_pairs.append((a, b))
                paired_ids.add(a.lineage_id)
                paired_ids.add(b.lineage_id)

    singles_or_widows = [a for a in retained if a.lineage_id not in paired_ids]

    # Pre-load retained LoRA tensors once
    lora_cache: Dict[str, Dict[str, torch.Tensor]] = {
        a.lineage_id: load_micro_lora_adapter(Path(a.lora_dir)) for a in retained
    }

    children: List[AgentLineage] = []
    child_counter = 0

    def _next_id() -> str:
        nonlocal child_counter
        child_counter += 1
        return f"{island_id}_g{next_generation:02d}_a{child_counter:02d}"

    # Track Paper I Thm 4.3 interference across pairs
    pair_interferences: List[float] = []

    # Optional elitism: preserve top-1 retained lineage damped toward anchor (Paper I Thm 4.6)
    # Strictly honors monogamy: if elite belongs to a mutual pair, preserve the zero-noise damped pair hybrid!
    if preserve_elite and retained and len(children) < target_pop_size:
        elite = retained[0]
        cid = _next_id()
        c_dir = lora_root / f"gen_{next_generation:04d}" / cid
        elite_pair = next(((a, b) for a, b in mutual_pairs if elite.lineage_id in (a.lineage_id, b.lineage_id)), None)
        if elite_pair is not None:
            pa, pb = elite_pair
            merged = merge_lora(strategy, lora_cache[pa.lineage_id], lora_cache[pb.lineage_id], pa.fitness + 0.05, pb.fitness + 0.05)
            damped = {k: v.float() * float(anchor_damping) for k, v in merged.items()}
            c_skill = crossover_skills(pa.skill, pb.skill, child_idx=0, stacktrace_hint="")
            c_parents = [pa.lineage_id, pb.lineage_id]
        else:
            damped = {k: v.float() * float(anchor_damping) for k, v in lora_cache[elite.lineage_id].items()}
            c_skill = (
                mutate_skill_from_stacktrace(elite.skill, elite.last_stacktrace, generation=next_generation)
                if elite.raw_tech_score < 0.999
                else elite.skill.compact(MAX_SKILL_TOKENS)
            )
            c_parents = [elite.lineage_id]
        save_micro_lora_adapter(
            c_dir, damped, rank=DEFAULT_LORA_RANK, lora_scale=DEFAULT_LORA_SCALE, base_model_name=base_model_name
        )
        children.append(
            AgentLineage(
                lineage_id=cid,
                island_id=island_id,
                merge_strategy=strategy,
                generation=next_generation,
                skill=c_skill,
                lora_dir=str(c_dir),
                parents=c_parents,
            )
        )

    # 1. Mutual pairs -> 2 hybrid children per pair (until target_pop_size reached)
    repro_round = 0
    while len(children) < target_pop_size:
        repro_round += 1
        made_any = False
        for a, b in mutual_pairs:
            if len(children) >= target_pop_size:
                break
            merged_base = merge_lora(strategy, lora_cache[a.lineage_id], lora_cache[b.lineage_id], a.fitness + 0.05, b.fitness + 0.05)
            # Apply Paper I Thm 4.6 damped geometric anchor
            merged_base = {k: v.float() * float(anchor_damping) for k, v in merged_base.items()}
            _, tsvm_diag = merge_lora_tsvm_paper1(lora_cache[a.lineage_id], lora_cache[b.lineage_id], a.fitness + 0.05, b.fitness + 0.05)
            pair_interferences.append(tsvm_diag["mean_abs_cosine_interference"])

            for c_idx in range(2):
                if len(children) >= target_pop_size:
                    break
                cid = _next_id()
                c_dir = lora_root / f"gen_{next_generation:04d}" / cid
                c_seed = abs(hash((cid, a.lineage_id, b.lineage_id, repro_round, c_idx))) & 0x7FFFFFFF
                c_tensors = mutate_micro_lora_tensors(
                    merged_base, seed=c_seed, sigma=lora_sigma * 0.75, weight_decay=weight_decay
                )
                save_micro_lora_adapter(
                    c_dir, c_tensors, rank=DEFAULT_LORA_RANK, lora_scale=DEFAULT_LORA_SCALE, base_model_name=base_model_name
                )
                hint = a.last_stacktrace if c_idx == 0 else b.last_stacktrace
                c_skill = crossover_skills(a.skill, b.skill, child_idx=c_idx, stacktrace_hint=hint)
                children.append(
                    AgentLineage(
                        lineage_id=cid,
                        island_id=island_id,
                        merge_strategy=strategy,
                        generation=next_generation,
                        skill=c_skill,
                        lora_dir=str(c_dir),
                        parents=[a.lineage_id, b.lineage_id],
                    )
                )
                made_any = True

        # 2. Singles and widows -> STRICTLY self-clone + mutation (NEVER crossed!)
        for s in singles_or_widows:
            if len(children) >= target_pop_size:
                break
            cid = _next_id()
            c_dir = lora_root / f"gen_{next_generation:04d}" / cid
            c_seed = abs(hash((cid, s.lineage_id, repro_round))) & 0x7FFFFFFF
            damped_s = {k: v.float() * float(anchor_damping) for k, v in lora_cache[s.lineage_id].items()}
            c_tensors = mutate_micro_lora_tensors(
                damped_s, seed=c_seed, sigma=lora_sigma, weight_decay=weight_decay
            )
            save_micro_lora_adapter(
                c_dir, c_tensors, rank=DEFAULT_LORA_RANK, lora_scale=DEFAULT_LORA_SCALE, base_model_name=base_model_name
            )
            c_skill = mutate_skill_from_stacktrace(s.skill, s.last_stacktrace, generation=next_generation)
            children.append(
                AgentLineage(
                    lineage_id=cid,
                    island_id=island_id,
                    merge_strategy=strategy,
                    generation=next_generation,
                    skill=c_skill,
                    lora_dir=str(c_dir),
                    parents=[s.lineage_id],
                )
            )
            made_any = True

        if not made_any:
            break

    report = {
        "island_id": island_id,
        "merge_strategy": strategy,
        "n_retained_breeders": len(retained),
        "n_mutual_pairs": len(mutual_pairs),
        "n_singles_or_widows": len(singles_or_widows),
        "n_hybrid_children": sum(1 for c in children if len(c.parents) == 2),
        "n_self_clones": sum(1 for c in children if len(c.parents) == 1),
        "anti_extinction_triggered": anti_extinction_triggered,
        "mean_pair_cosine_interference": round(float(np.mean(pair_interferences)) if pair_interferences else 0.0, 5),
    }
    return children, report
