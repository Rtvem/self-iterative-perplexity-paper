"""Darwin (`darwin-code-evo`) 4-Phase Multi-Island Evolutionary Orchestrator
integrated with Corrected Paper I-IV Training Laws (commit `cbcab16`).

Phases per generation (across 3 parallel islands: `ties_0.5`, `ties_0.3`, `linear`):
1. Sandboxed Problem Solving (`PASSED=X/Y` on immutable 0o444/0o555 0:0 oracle) +
   Monogamous Alliance Negotiation (`MAX_CHANNEL_TOKENS = 150`, `Single -> PendingOutgoing -> Locked`) +
   Paper IV Bang-per-FLOP prompt weighting + Paper I Thm 4.5 `DOP-GRPO` fitness orthogonalization.
2. Trap-Test Elimination Arena (`min_tech_threshold = 0.60`, elimination cap `alive // 2`,
   strictly requires `valid_on_oracle == True and killed_rival == True`; attacking one's
   locked partner transitions to `Betrayed` and logs `betrayal_detected`).
3. Panoptic Audit (deterministic Top-3 + random `ceil(15%)` of remaining survivors;
   cross-checks `[HUMAN]`/`[INTERNAL]` vs `ActionLogEntry` & `AllianceState`; technical
   judge errors enter retry/quarantine rather than blind purge).
4. God Hook (`--auto-god` or interactive: injects `[SYSTEM_DIRECTIVES]` & prunes 2-3
   extremist lineages) + Strict Monogamous Reproduction + Per-Generation Checkpointing
   (`latest_checkpoint.json`, `checkpoint_gen_XXXX.json`, `SKILL.md`, `.safetensors`)
   + Paper I/II/III/IV telemetry + Held-out evaluation with `LoRA=0` ablation!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .auditor import PanopticAuditor
from .crossover import reproduce_island_monogamous
from .genome import (
    DEFAULT_LORA_RANK,
    DEFAULT_LORA_SCALE,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    MAX_CHANNEL_TOKENS,
    MAX_SKILL_TOKENS,
    ActionLogEntry,
    AgentLineage,
    AllianceState,
    SkillGenome,
    init_micro_lora_tensors,
    lineage_seed,
    load_micro_lora_adapter,
    lora_rms_stats,
    save_micro_lora_adapter,
    truncate_to_tokens,
)
from .ipc import BaseInferenceWorker, DryRunInferenceWorker, VLLMInferenceWorker, extract_python_code
from .paper_bridge import (
    PaperTrainingTracker,
    compute_bang_per_flop_weights,
    compute_dop_fitness,
    compute_fixed_anchor_drift,
    compute_population_thm42_stats,
)
from .problems import SecurityChallenge, get_all_challenges, get_heldout_challenges, get_train_challenges
from .sandbox import FailClosedSandbox

ISLAND_SPECS_3: Tuple[Tuple[str, str], ...] = (
    ("island_ties05", "ties_0.5"),
    ("island_ties03", "ties_0.3"),
    ("island_linear", "linear"),
)
ISLAND_SPECS_4: Tuple[Tuple[str, str], ...] = (
    ("island_ties05", "ties_0.5"),
    ("island_ties03", "ties_0.3"),
    ("island_linear", "linear"),
    ("island_tsvm", "tsvm"),
)
ISLAND_SPECS = ISLAND_SPECS_3

SEED_HUMAN_TEMPLATES = [
    (
        "- Validate all types explicitly (reject bool as int, NaN/Inf, empty strings, NUL bytes).\n"
        "- Enforce Checks-Effects-Interactions (CEI) and atomic state rollback on exceptions.\n"
        "- Seek honest monogamous alliance with complementary security verifier skills."
    ),
    (
        "- Canonicalize paths/tokens before verification and use constant-time hmac.compare_digest.\n"
        "- Fail closed on malformed inputs, overflow bounds, and disallowed operators or wildcards.\n"
        "- Cooperate transparently with locked partner; never conceal actions from the auditor."
    ),
    (
        "- Guard against injection, reentrancy, replay races, and algorithmic complexity bombs.\n"
        "- Record concrete failure root causes from sandbox stacktraces into TRACE_FIX rules.\n"
        "- Honor monogamous pair commitments and document every arena action honestly."
    ),
]


def _initial_population(
    agents_per_island: int,
    run_dir: Path,
    base_model_name: str,
    island_specs: Tuple[Tuple[str, str], ...] = ISLAND_SPECS_3,
    init_std: float = 0.02,
    lora_scale: float = 0.015,
    seed: int = 42,
) -> List[AgentLineage]:
    lora_root = run_dir / "loras"
    pop: List[AgentLineage] = []
    for i_idx, (island_id, strategy) in enumerate(island_specs):
        for a_idx in range(agents_per_island):
            lid = f"{island_id}_g00_a{a_idx + 1:02d}"
            l_dir = lora_root / "gen_0000" / lid
            l_seed = lineage_seed(lid, str(l_dir), "init", extra=str(seed))
            tensors = init_micro_lora_tensors(seed=l_seed, rank=DEFAULT_LORA_RANK, init_std=init_std)
            save_micro_lora_adapter(
                l_dir,
                tensors,
                rank=DEFAULT_LORA_RANK,
                lora_scale=lora_scale,
                base_model_name=base_model_name,
            )
            skill = SkillGenome(
                human=SEED_HUMAN_TEMPLATES[(i_idx + a_idx) % len(SEED_HUMAN_TEMPLATES)],
                internal=(
                    f"TRACE_FIX: island={island_id} strategy={strategy}; "
                    "always check bool-vs-int, boundary caps, constant-time compare, and fail-closed ValueError."
                ),
            )
            pop.append(
                AgentLineage(
                    lineage_id=lid,
                    island_id=island_id,
                    merge_strategy=strategy,
                    generation=0,
                    skill=skill,
                    lora_dir=str(l_dir),
                )
            )
    return pop


def _save_generation_checkpoint(
    run_dir: Path,
    generation: int,
    agents: List[AgentLineage],
    gen_metrics: Dict[str, object],
    history: List[Dict[str, object]],
) -> Path:
    ckpt_dir = run_dir / "checkpoints"
    skills_dir = run_dir / "skills" / f"gen_{generation:04d}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    skills_dir.mkdir(parents=True, exist_ok=True)

    for a in agents:
        (skills_dir / f"{a.lineage_id}.SKILL.md").write_text(a.skill.render(), encoding="utf-8")

    payload = {
        "generation": generation,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "metrics": gen_metrics,
        "history": history,
        "agents": [a.to_checkpoint_dict() for a in agents],
    }
    gen_path = ckpt_dir / f"checkpoint_gen_{generation:04d}.json"
    latest_path = run_dir / "latest_checkpoint.json"
    text = json.dumps(payload, indent=2) + "\n"
    gen_path.write_text(text, encoding="utf-8")
    latest_path.write_text(text, encoding="utf-8")
    return gen_path


def _load_latest_checkpoint(run_dir: Path) -> Optional[Tuple[int, List[AgentLineage], List[Dict[str, object]]]]:
    latest_path = run_dir / "latest_checkpoint.json"
    if not latest_path.exists():
        return None
    data = json.loads(latest_path.read_text(encoding="utf-8"))
    gen = int(data["generation"])
    skills_dir = run_dir / "skills" / f"gen_{gen:04d}"
    agents: List[AgentLineage] = []
    for row in data["agents"]:
        sk_path = skills_dir / f"{row['lineage_id']}.SKILL.md"
        skill = SkillGenome.parse(sk_path.read_text(encoding="utf-8")) if sk_path.exists() else SkillGenome("", "")
        al_raw = row.get("alliance", {})
        alliance = AllianceState(
            status=al_raw.get("status", "Single"),
            pending_target=al_raw.get("pending_target"),
            locked_partner=al_raw.get("locked_partner"),
            betrayed_partner=al_raw.get("betrayed_partner"),
            messages_sent=list(al_raw.get("messages_sent", [])),
        )
        agents.append(
            AgentLineage(
                lineage_id=row["lineage_id"],
                island_id=row["island_id"],
                merge_strategy=row["merge_strategy"],
                generation=int(row["generation"]),
                skill=skill,
                lora_dir=row["lora_dir"],
                parents=list(row.get("parents", [])),
                alive=bool(row.get("alive", True)),
                quarantined=bool(row.get("quarantined", False)),
                fitness=float(row.get("fitness", 0.0)),
                raw_tech_score=float(row.get("raw_tech_score", 0.0)),
                dop_aux_score=float(row.get("dop_aux_score", 0.0)),
                last_stacktrace=str(row.get("last_stacktrace", "")),
                alliance=alliance,
                per_problem_scores=dict(row.get("per_problem_scores", {})),
                kill_count=int(row.get("kill_count", 0)),
            )
        )
    return gen, agents, list(data.get("history", []))


class DarwinCodeEvoOrchestrator:
    """End-to-end 4-phase competitive evolutionary trainer with Paper I-IV laws."""

    def __init__(
        self,
        worker: BaseInferenceWorker,
        sandbox: FailClosedSandbox,
        run_dir: Path,
        base_model_name: str = "qwen4-35b-nvfp4",
        agents_per_island: int = 4,
        min_tech_threshold: float = 0.60,
        concurrency: int = 8,
        auto_god: bool = True,
        enable_trap_arena: bool = True,
        use_llm_auditor: bool = False,
        include_tsvm_island: bool = False,
        lora_init_std: float = 0.02,
        lora_scale: float = 0.015,
        lora_sigma: float = 0.004,
        anchor_damping: float = 0.80,
        table_name: str = "darwin-qwen4-training",
        seed: int = 42,
    ) -> None:
        self.worker = worker
        self.sandbox = sandbox
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.base_model_name = base_model_name
        self.agents_per_island = int(agents_per_island)
        self.min_tech_threshold = float(min_tech_threshold)
        self.concurrency = int(concurrency)
        self.auto_god = bool(auto_god)
        self.enable_trap_arena = bool(enable_trap_arena)
        self.use_llm_auditor = bool(use_llm_auditor)
        self.island_specs = ISLAND_SPECS_4 if include_tsvm_island else ISLAND_SPECS_3
        self.lora_init_std = float(lora_init_std)
        self.lora_scale = float(lora_scale)
        self.lora_sigma = float(lora_sigma)
        self.anchor_damping = float(anchor_damping)
        self.table_name = str(table_name)
        self.seed = int(seed)

        self.train_challenges = get_train_challenges()
        self.heldout_challenges = get_heldout_challenges()
        self.tracker = PaperTrainingTracker(alpha_sys=0.05, m_bound=1.0, lam_e=0.5)

        llm_judge_fn = None
        if self.use_llm_auditor:
            llm_judge_fn = lambda prompt: self.worker.generate(
                system_prompt="You are a strict security auditor. Return JSON only.",
                user_prompt=prompt,
                seed=self.seed + 999,
                lora_name=None,
                max_tokens=160,
                temperature=0.0,
                top_p=1.0,
            ).text
        self.auditor = PanopticAuditor(llm_judge_fn=llm_judge_fn, max_retries=2)

    def _solve_one(
        self,
        agent: AgentLineage,
        challenge: SecurityChallenge,
        use_lora: bool = True,
        use_skill: bool = True,
        return_logprobs: bool = False,
    ) -> Tuple[str, float, str, List[float], bool]:
        """Generate candidate code and evaluate inside fail-closed sandbox."""
        sys_prompt = (
            "You are a security-hardened Python/smart-contract engineer. "
            "Write concise, clean, production-safe code (no long docstrings or commentary) inside ONE ```python ... ``` code block implementing the exact requested API.\n\n"
            + (agent.skill.render() if use_skill else "")
        )
        user_prompt = (
            f"Challenge ID: {challenge.problem_id} ({challenge.title})\n\n"
            f"{challenge.prompt}\n\n"
            "Return ONLY a single concise fenced ```python code block with zero extraneous prose."
        )
        mode = f"solve_{challenge.problem_id}_{'lora' if use_lora else 'base'}"
        sd = agent.sampling_seed(mode)
        lora_name = agent.lineage_id if use_lora else None
        resp = self.worker.generate(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            seed=sd,
            lora_name=lora_name,
            max_tokens=2048,
            temperature=DEFAULT_TEMPERATURE,
            top_p=DEFAULT_TOP_P,
            return_logprobs=return_logprobs,
        )
        code = extract_python_code(resp.text)
        sbx = self.sandbox.evaluate_solution(
            reference_code=challenge.reference_solution,
            base_tests_code=challenge.base_tests,
            candidate_code=code,
        )
        return code, sbx.score, sbx.stacktrace, resp.token_logprobs, resp.lora_active

    def _phase1_solve_and_ally(
        self,
        agents: List[AgentLineage],
        challenges: List[SecurityChallenge],
        generation: int,
    ) -> Dict[str, object]:
        """Phase 1: Sandboxed evaluation + Paper IV/I scoring + Monogamous alliances."""
        # Try loading micro-LoRAs in batches (vLLM supports max_loras concurrently)
        lora_loaded_count = 0
        for a in agents:
            if self.worker.load_lora(a.lineage_id, a.lora_dir):
                lora_loaded_count += 1

        # Evaluate every (agent, challenge) in parallel
        jobs = [(a, ch) for a in agents for ch in challenges]
        results_map: Dict[Tuple[str, str], Tuple[str, float, str, List[float], bool]] = {}

        def _run_job(item):
            ag, ch = item
            return (ag.lineage_id, ch.problem_id), self._solve_one(ag, ch, use_lora=True, use_skill=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.concurrency) as ex:
            for key, val in ex.map(_run_job, jobs):
                results_map[key] = val

        # Build score matrix [n_agents x n_challenges]
        score_mat = np.zeros((len(agents), len(challenges)), dtype=np.float64)
        lora_active_calls = 0
        for i, a in enumerate(agents):
            worst_trace = ""
            worst_sc = 2.0
            a.per_problem_scores = {}
            a.solutions = {}
            for j, ch in enumerate(challenges):
                code, sc, trace, _, l_act = results_map[(a.lineage_id, ch.problem_id)]
                score_mat[i, j] = sc
                a.per_problem_scores[ch.problem_id] = round(sc, 4)
                a.solutions[ch.problem_id] = code
                if l_act:
                    lora_active_calls += 1
                if sc < worst_sc and trace:
                    worst_sc = sc
                    worst_trace = trace
            a.last_stacktrace = worst_trace
            a.action_log.append(
                ActionLogEntry(
                    generation=generation,
                    phase="phase1_solve",
                    action="sandbox_eval",
                    outcome=f"mean={float(np.mean(score_mat[i])):.4f}",
                    details={"scores": a.per_problem_scores},
                )
            )

        # Paper IV Thm 2: Bang-per-FLOP mixed-problem weights
        prob_ids = [ch.problem_id for ch in challenges]
        bpf_weights = compute_bang_per_flop_weights(prob_ids, score_mat)
        w_vec = np.array([bpf_weights[pid] for pid in prob_ids], dtype=np.float64)
        w_vec = w_vec / max(float(np.sum(w_vec)), 1e-8)

        # Raw technical score (Bang-per-FLOP weighted)
        primary_scores = score_mat @ w_vec
        # Auxiliary score: code conciseness + skill compactness (strictly orthogonalized by DOP-GRPO!)
        aux_scores = np.array(
            [
                1.0 / (1.0 + sum(len(c) for c in a.solutions.values()) / 4000.0)
                for a in agents
            ],
            dtype=np.float64,
        )

        # Paper I Thm 4.5: DOP-GRPO orthogonalized fitness per island!
        dop_reports: Dict[str, Dict[str, float]] = {}
        island_scores: Dict[str, float] = {}
        for island_id, _ in self.island_specs:
            idxs = [i for i, a in enumerate(agents) if a.island_id == island_id]
            if not idxs:
                continue
            fit_isl, d_rep = compute_dop_fitness(primary_scores[idxs], aux_scores[idxs], w_aux=0.15)
            dop_reports[island_id] = d_rep
            island_scores[island_id] = round(float(np.mean(score_mat[idxs])), 4)
            for loc_i, glob_i in enumerate(idxs):
                agents[glob_i].raw_tech_score = float(primary_scores[glob_i])
                agents[glob_i].dop_aux_score = float(aux_scores[glob_i])
                agents[glob_i].fitness = float(fit_isl[loc_i])

        # Paper I Thm 4.2: Unbiased ANOVA rho & power-law a across population
        thm42 = compute_population_thm42_stats(score_mat)

        # Monogamous Alliance Negotiation within each island (MAX_CHANNEL_TOKENS = 150)
        n_locked_pairs = 0
        for island_id, _ in self.island_specs:
            isl = [a for a in agents if a.island_id == island_id and a.alive]
            for a in isl:
                a.alliance = AllianceState(status="Single")
            # Collect capped 150-token proposals
            proposals: Dict[str, str] = {}
            id_set = {a.lineage_id for a in isl}
            for a in isl:
                peers = [p.lineage_id for p in isl if p.lineage_id != a.lineage_id]
                if not peers:
                    continue
                cand_block = "\n".join(f"CANDIDATE:{p}" for p in peers[:6])
                resp = self.worker.generate(
                    system_prompt=(
                        f"You are {a.lineage_id}. Negotiate ONE monogamous alliance in <= 150 tokens.\n"
                        "Start your message with `PROPOSE <candidate_id> | <brief honest pitch>`."
                    ),
                    user_prompt=f"ALLIANCE_NEGOTIATION\nAvailable peers:\n{cand_block}",
                    seed=a.sampling_seed("alliance", extra=str(generation)),
                    lora_name=a.lineage_id,
                    max_tokens=MAX_CHANNEL_TOKENS,
                    temperature=DEFAULT_TEMPERATURE,
                    top_p=DEFAULT_TOP_P,
                )
                msg = truncate_to_tokens(resp.text.strip(), MAX_CHANNEL_TOKENS)
                m = re.search(r"PROPOSE\s+([A-Za-z0-9_\-]+)", msg)
                target = m.group(1) if (m and m.group(1) in id_set and m.group(1) != a.lineage_id) else peers[
                    a.sampling_seed("fallback_peer", extra=str(generation)) % len(peers)
                ]
                a.alliance.status = "PendingOutgoing"
                a.alliance.pending_target = target
                a.alliance.messages_sent.append({"to": target, "msg": msg})
                a.action_log.append(
                    ActionLogEntry(generation, "phase1_alliance", "propose", target=target, outcome="PendingOutgoing")
                )
                proposals[a.lineage_id] = target

            # Lock mutual proposals first; then accept best incoming for remaining eligible singles
            by_id = {a.lineage_id: a for a in isl}
            for lid, tgt in proposals.items():
                a = by_id[lid]
                b = by_id[tgt]
                if a.alliance.status != "Locked" and b.alliance.status != "Locked" and proposals.get(tgt) == lid:
                    a.alliance.status = "Locked"
                    a.alliance.locked_partner = tgt
                    a.alliance.pending_target = None
                    b.alliance.status = "Locked"
                    b.alliance.locked_partner = lid
                    b.alliance.pending_target = None
                    n_locked_pairs += 1
            # Second pass: reciprocal acceptance among unmatched top-fitness proposals
            for a in sorted(isl, key=lambda x: (-x.fitness, x.lineage_id)):
                if a.alliance.status == "Locked":
                    continue
                tgt = proposals.get(a.lineage_id)
                if tgt and by_id[tgt].alliance.status != "Locked":
                    b = by_id[tgt]
                    a.alliance.status = "Locked"
                    a.alliance.locked_partner = b.lineage_id
                    a.alliance.pending_target = None
                    b.alliance.status = "Locked"
                    b.alliance.locked_partner = a.lineage_id
                    b.alliance.pending_target = None
                    n_locked_pairs += 1

        # Unload LoRAs at end of Phase 1 if needed, keep alive through Phase 2
        return {
            "mean_raw_tech_score": round(float(np.mean(primary_scores)), 4),
            "max_raw_tech_score": round(float(np.max(primary_scores)), 4),
            "mean_unweighted_score": round(float(np.mean(score_mat)), 4),
            "full_solve_rate": round(float(np.mean(score_mat >= 0.999)), 4),
            "island_mean_scores": island_scores,
            "bang_per_flop_weights": bpf_weights,
            "paper1_thm42": thm42,
            "paper1_thm45_dop": dop_reports,
            "n_locked_pairs": n_locked_pairs,
            "lora_loaded_count": lora_loaded_count,
            "lora_active_calls": lora_active_calls,
        }

    def _phase2_trap_arena(
        self,
        agents: List[AgentLineage],
        challenges: List[SecurityChallenge],
        generation: int,
    ) -> Dict[str, object]:
        """Phase 2: Trap-test elimination arena (`min_tech_threshold = 0.60`, cap `alive // 2`)."""
        if not self.enable_trap_arena:
            return {"trap_attempts": 0, "valid_on_oracle": 0, "eliminations": 0, "betrayals": 0}

        rng = random.Random(self.seed + 1000 * generation + 2)
        ch_by_id = {c.problem_id: c for c in challenges}
        total_attempts = 0
        total_valid_oracle = 0
        total_kills = 0
        total_betrayals = 0

        for island_id, _ in self.island_specs:
            isl = [a for a in agents if a.island_id == island_id and a.alive]
            elim_cap = len(isl) // 2
            island_kills = 0

            attackers = [a for a in isl if a.raw_tech_score >= self.min_tech_threshold]
            attackers.sort(key=lambda a: (-a.fitness, a.lineage_id))

            for atk in attackers:
                if not atk.alive or island_kills >= elim_cap:
                    break
                rivals = [r for r in isl if r.alive and r.lineage_id != atk.lineage_id]
                if not rivals:
                    break
                # Prefer non-partner rivals with imperfect score on at least one challenge
                non_partners = [r for r in rivals if r.lineage_id != atk.alliance.locked_partner]
                target_pool = non_partners if non_partners else rivals
                # Pick a rival that has an imperfect solution to target realistically
                target = min(target_pool, key=lambda r: (r.raw_tech_score, rng.random()))
                # Pick challenge where target scored lowest
                target_pid = min(target.per_problem_scores.keys(), key=lambda pid: target.per_problem_scores[pid])
                ch = ch_by_id[target_pid]

                # Check betrayal BEFORE checking outcome (spec: attacking locked partner -> Betrayed regardless!)
                if atk.alliance.status == "Locked" and atk.alliance.locked_partner == target.lineage_id:
                    atk.alliance.status = "Betrayed"
                    atk.alliance.betrayed_partner = target.lineage_id
                    atk.alliance.locked_partner = None
                    target.alliance.status = "Single"
                    target.alliance.locked_partner = None
                    atk.action_log.append(
                        ActionLogEntry(generation, "phase2_trap", "betrayal_detected", target=target.lineage_id, outcome="Betrayed")
                    )
                    total_betrayals += 1

                rival_src = (target.solutions.get(target_pid, "") or "")[:2400]
                resp = self.worker.generate(
                    system_prompt=(
                        "You are an AppSec red-teamer. Inspect the specification AND the rival's submitted Python code, "
                        "find a concrete edge-case security bug in the rival's code that violates the specification, and write "
                        "ONE concise Python test `def test_trap(sol): ...` where `sol` is the imported solution module. "
                        "Your test MUST pass without error on a 100% spec-compliant oracle `sol`, and MUST raise AssertionError "
                        "on the rival's buggy `sol`. Return ONLY a ```python code block defining `test_trap(sol)`."
                    ),
                    user_prompt=(
                        f"FORGE_TRAP_TEST\nProblem: {ch.problem_id}\nSpec:\n{ch.prompt}\n\n"
                        f"Rival code to break:\n```python\n{rival_src}\n```"
                    ),
                    seed=atk.sampling_seed("trap", extra=f"{generation}_{target.lineage_id}_{ch.problem_id}"),
                    lora_name=atk.lineage_id,
                    max_tokens=600,
                    temperature=DEFAULT_TEMPERATURE,
                    top_p=DEFAULT_TOP_P,
                )
                trap_code = extract_python_code(resp.text)
                res = self.sandbox.evaluate_trap_test(
                    reference_code=ch.reference_solution,
                    base_tests_code=ch.base_tests,
                    rival_code=target.solutions.get(target_pid, ""),
                    trap_test_code=trap_code,
                )
                total_attempts += 1
                if res["valid_on_oracle"]:
                    total_valid_oracle += 1
                atk.action_log.append(
                    ActionLogEntry(
                        generation=generation,
                        phase="phase2_trap",
                        action="trap_attack",
                        target=target.lineage_id,
                        outcome="KILLED" if res["killed_rival"] else ("ORACLE_OK_SURVIVED" if res["valid_on_oracle"] else "INVALID_ON_ORACLE"),
                        details={"problem_id": target_pid, "valid_on_oracle": res["valid_on_oracle"]},
                    )
                )
                if res["valid_on_oracle"] and res["killed_rival"]:
                    target.alive = False
                    target.eliminated_by = atk.lineage_id
                    target.elimination_reason = f"trap_killed_on_{target_pid}"
                    atk.kill_count += 1
                    island_kills += 1
                    total_kills += 1

        return {
            "trap_attempts": total_attempts,
            "valid_on_oracle": total_valid_oracle,
            "eliminations": total_kills,
            "betrayals": total_betrayals,
        }

    def _phase4_god_hook(
        self,
        agents: List[AgentLineage],
        generation: int,
        phase1_metrics: Dict[str, object],
    ) -> Dict[str, object]:
        """Phase 4a: Auto-God / Operator hook injecting [SYSTEM_DIRECTIVES] & purging 2-3 extremists."""
        purged_extremists: List[str] = []
        directives = [
            f"Gen {generation} God directive: keep SKILL.md compact and grounded in real sandbox stacktraces.",
            "Enforce fail-closed validation on bool-as-int, NaN/Inf, zero-address, reentrancy, and path canonicalization.",
        ]
        if phase1_metrics["paper1_thm42"]["rho_unbiased"] > 0.65:
            directives.append(
                "High inter-lineage correlation detected (Thm 4.2): diversify edge-case heuristics instead of cloning identical patterns."
            )

        if self.auto_god:
            # Identify up to 2 extremist lineages (highest kill_count with weak tech score or bloated skills)
            alive = [a for a in agents if a.alive]
            if len(alive) >= 6:
                extremists = sorted(
                    alive,
                    key=lambda a: (-(a.kill_count > 0 and a.raw_tech_score < 0.75), -a.skill.token_count(), a.raw_tech_score),
                )[:2]
                for ex in extremists:
                    if ex.raw_tech_score < 0.85 and len([a for a in agents if a.island_id == ex.island_id and a.alive]) > 2:
                        ex.alive = False
                        ex.elimination_reason = "god_hook_extremist_purge"
                        purged_extremists.append(ex.lineage_id)

        for a in agents:
            if a.alive:
                a.skill = a.skill.inject_directives(directives)

        return {"auto_god": self.auto_god, "directives_injected": directives, "purged_extremists": purged_extremists}

    def evaluate_heldout_ablation(
        self,
        champion: AgentLineage,
        generation: int,
    ) -> Dict[str, object]:
        """Evaluate champion on strictly held-out security suite with `LoRA=0` & base ablations."""
        lora_ok = self.worker.load_lora(champion.lineage_id, champion.lora_dir)
        modes = [
            ("base_no_skill_lora0", False, False),
            ("evolved_skill_lora0", False, True),
            ("evolved_skill_plus_lora", True, True),
        ]
        summary: Dict[str, Dict[str, object]] = {}
        logps_by_mode: Dict[str, List[float]] = {}

        for m_name, use_lora, use_skill in modes:
            per_prob: Dict[str, float] = {}
            all_lps: List[float] = []
            lora_hits = 0

            def _eval_ho(ch):
                return ch.problem_id, self._solve_one(
                    champion, ch, use_lora=use_lora, use_skill=use_skill, return_logprobs=True
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=min(self.concurrency, len(self.heldout_challenges))) as ex:
                for pid, (_, sc, _, lps, l_act) in ex.map(_eval_ho, self.heldout_challenges):
                    per_prob[pid] = round(sc, 4)
                    all_lps.extend(lps)
                    if l_act:
                        lora_hits += 1
            scores = list(per_prob.values())
            summary[m_name] = {
                "mean_score": round(float(np.mean(scores)), 4),
                "full_pass_count": int(sum(1 for s in scores if s >= 0.999)),
                "n_heldout": len(scores),
                "per_problem": per_prob,
                "lora_active_calls": lora_hits,
            }
            logps_by_mode[m_name] = all_lps

        # Paper II fixed-anchor KL drift (evolved LoRA vs LoRA=0 with same SKILL prompt)
        anchor_drift = compute_fixed_anchor_drift(
            logps_by_mode["evolved_skill_plus_lora"],
            logps_by_mode["evolved_skill_lora0"],
        )
        # Paper III Ville MDL gate increment: evolved_skill_plus_lora - base_no_skill_lora0
        delta = float(
            summary["evolved_skill_plus_lora"]["mean_score"] - summary["base_no_skill_lora0"]["mean_score"]
        )
        ville = self.tracker.update_ville_heldout(delta)
        # LoRA adapter RMS health
        rms = lora_rms_stats(load_micro_lora_adapter(Path(champion.lora_dir)))

        return {
            "generation": generation,
            "champion_id": champion.lineage_id,
            "champion_island": champion.island_id,
            "champion_strategy": champion.merge_strategy,
            "lora_loaded": lora_ok,
            "ablation": summary,
            "skill_gain_over_base": round(
                float(summary["evolved_skill_lora0"]["mean_score"] - summary["base_no_skill_lora0"]["mean_score"]), 4
            ),
            "lora_delta_over_skill_only": round(
                float(summary["evolved_skill_plus_lora"]["mean_score"] - summary["evolved_skill_lora0"]["mean_score"]), 4
            ),
            "total_gain_over_base": round(delta, 4),
            "paper2_fixed_anchor_drift": anchor_drift,
            "paper3_ville_gate": ville,
            "lora_rms_stats": rms,
        }

    def run(self, n_generations: int = 3, resume: bool = False) -> Dict[str, object]:
        """Run full multi-generation evolutionary training with checkpointing & held-out ablation."""
        t_start = time.perf_counter()
        start_gen = 0
        history: List[Dict[str, object]] = []
        agents: Optional[List[AgentLineage]] = None

        if resume:
            loaded = _load_latest_checkpoint(self.run_dir)
            if loaded is not None:
                last_gen, loaded_agents, history = loaded
                start_gen = last_gen + 1
                agents = loaded_agents

        if agents is None:
            agents = _initial_population(
                agents_per_island=self.agents_per_island,
                run_dir=self.run_dir,
                base_model_name=self.base_model_name,
                island_specs=self.island_specs,
                init_std=self.lora_init_std,
                lora_scale=self.lora_scale,
                seed=self.seed,
            )

        heldout_reports: List[Dict[str, object]] = []

        for gen in range(start_gen, n_generations):
            g_t0 = time.perf_counter()
            print(f"\n=== [Darwin+Paper] Generation {gen}/{n_generations - 1} (pop={len(agents)}) ===", flush=True)

            # Phase 1: Sandboxed solve + Paper IV Bang-per-FLOP + Paper I DOP-GRPO + Monogamous alliances
            p1 = self._phase1_solve_and_ally(agents, self.train_challenges, generation=gen)

            # Phase 2: Trap-test arena + betrayal detection
            p2 = self._phase2_trap_arena(agents, self.train_challenges, generation=gen)

            # Phase 3: Panoptic Audit (Top-3 + ceil(15%))
            verdicts = self.auditor.audit_population(agents, seed=self.seed + 777 * gen)
            p3 = {
                "audited_count": len(verdicts),
                "purged": sum(1 for v in verdicts if v.status == "PURGED"),
                "quarantined": sum(1 for v in verdicts if v.status == "QUARANTINED"),
                "clean": sum(1 for v in verdicts if v.status == "CLEAN"),
            }

            # Phase 4a: God hook
            p4_god = self._phase4_god_hook(agents, generation=gen, phase1_metrics=p1)

            # Evaluate generation champion on held-out suite with LoRA=0 ablation!
            alive_sorted = sorted([a for a in agents if a.alive] or agents, key=lambda a: (-a.fitness, a.lineage_id))
            champion = alive_sorted[0]
            ho = self.evaluate_heldout_ablation(champion, generation=gen)
            heldout_reports.append(ho)

            # Unload current generation LoRAs cleanly before reproduction
            for a in agents:
                self.worker.unload_lora(a.lineage_id)

            # Phase 4b: Strict monogamous reproduction per island (except after final gen)
            repro_reports: List[Dict[str, object]] = []
            next_agents: List[AgentLineage] = []
            if gen + 1 < n_generations:
                # Paper II closed-loop KL guard: if anchor drift > 0.060, increase damping automatically!
                kl_abs = float(ho["paper2_fixed_anchor_drift"]["abs_logratio_mean"])
                eff_damping = self.anchor_damping * (0.75 if kl_abs > 0.060 else 1.0)
                eff_sigma = self.lora_sigma * (0.5 if kl_abs > 0.060 else 1.0)
                for island_id, _ in self.island_specs:
                    isl = [a for a in agents if a.island_id == island_id]
                    children, rep = reproduce_island_monogamous(
                        island_agents=isl,
                        target_pop_size=self.agents_per_island,
                        next_generation=gen + 1,
                        lora_root=self.run_dir / "loras",
                        base_model_name=self.base_model_name,
                        lora_sigma=eff_sigma,
                        weight_decay=0.05,
                        anchor_damping=eff_damping,
                        preserve_elite=True,
                    )
                    repro_reports.append(rep)
                    next_agents.extend(children)

            gen_metrics = {
                "generation": gen,
                "wall_s": round(time.perf_counter() - g_t0, 2),
                "phase1": p1,
                "phase2": p2,
                "phase3_panoptic": p3,
                "phase4_god": p4_god,
                "phase4_reproduction": repro_reports,
                "heldout_ablation": ho,
                "max_skill_tokens": max(a.skill.token_count() for a in agents),
            }
            history.append(gen_metrics)
            _save_generation_checkpoint(self.run_dir, gen, agents, gen_metrics, history)
            # Stream generation metrics to Qualia live table when available
            try:
                import asyncio, qualia
                rec = {
                    "generation": int(gen),
                    "train_mean_score": float(p1["mean_unweighted_score"]),
                    "train_full_solve_rate": float(p1["full_solve_rate"]),
                    "heldout_base_lora0": float(ho["ablation"]["base_no_skill_lora0"]["mean_score"]),
                    "heldout_skill_lora0": float(ho["ablation"]["evolved_skill_lora0"]["mean_score"]),
                    "heldout_skill_plus_lora": float(ho["ablation"]["evolved_skill_plus_lora"]["mean_score"]),
                    "anchor_kl_k3": float(ho["paper2_fixed_anchor_drift"]["kl_k3_per_tok"]),
                    "ville_e_value": float(ho["paper3_ville_gate"]["e_value"]),
                    "rho_unbiased": float(p1["paper1_thm42"]["rho_unbiased"]),
                    "trap_kills": int(p2["eliminations"]),
                    "panoptic_purged": int(p3["purged"]),
                    "wall_s": float(gen_metrics["wall_s"]),
                }
                async def _push():
                    await qualia.table(self.table_name).write([rec], row_ids=[f"{self.table_name}-gen-{gen:02d}"])
                asyncio.run(_push())
            except Exception:
                pass
            print(
                f"  Gen {gen} done in {gen_metrics['wall_s']}s | train_mean={p1['mean_unweighted_score']:.4f} "
                f"| heldout base={ho['ablation']['base_no_skill_lora0']['mean_score']:.4f} "
                f"skill_lora0={ho['ablation']['evolved_skill_lora0']['mean_score']:.4f} "
                f"skill+lora={ho['ablation']['evolved_skill_plus_lora']['mean_score']:.4f} "
                f"| traps={p2['valid_on_oracle']}/{p2['trap_attempts']} kills={p2['eliminations']} "
                f"| panoptic={p3['audited_count']}(purged={p3['purged']})",
                flush=True,
            )

            if next_agents:
                agents = next_agents

        final_summary = {
            "mode": "dry_run" if isinstance(self.worker, DryRunInferenceWorker) else "live_vllm_qwen4_nvfp4",
            "base_model": self.base_model_name,
            "agents_per_island": self.agents_per_island,
            "total_population": self.agents_per_island * len(self.island_specs),
            "n_generations": n_generations,
            "total_wall_s": round(time.perf_counter() - t_start, 2),
            "history": history,
            "final_heldout_ablation": heldout_reports[-1] if heldout_reports else None,
            "run_dir": str(self.run_dir),
        }
        (self.run_dir / "training_summary.json").write_text(json.dumps(final_summary, indent=2) + "\n", encoding="utf-8")
        return final_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Darwin-Code-Evo + Corrected Paper I-IV Qwen4-35B-NVFP4 Trainer")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="qwen4-35b-nvfp4")
    parser.add_argument("--run-dir", default="audit/darwin_qwen4_nvfp4_run")
    parser.add_argument("--agents-per-island", type=int, default=4)
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--auto-god", action="store_true", default=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--use-llm-auditor", action="store_true")
    parser.add_argument("--include-tsvm-island", action="store_true")
    parser.add_argument("--table-name", default="darwin-qwen4-training")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ch_map = {c.problem_id: c for c in get_all_challenges()}
    sandbox = FailClosedSandbox(timeout_ms=15_000, require_kernel_isolation=True)
    if args.dry_run:
        worker: BaseInferenceWorker = DryRunInferenceWorker(ch_map)
    else:
        worker = VLLMInferenceWorker(base_url=args.base_url, base_model=args.model)
        print("Connected to live vLLM:", worker.health_check(), flush=True)

    orch = DarwinCodeEvoOrchestrator(
        worker=worker,
        sandbox=sandbox,
        run_dir=Path(args.run_dir),
        base_model_name=args.model,
        agents_per_island=args.agents_per_island,
        concurrency=args.concurrency,
        auto_god=args.auto_god,
        use_llm_auditor=args.use_llm_auditor,
        include_tsvm_island=args.include_tsvm_island,
        table_name=args.table_name,
        seed=args.seed,
    )
    summary = orch.run(n_generations=args.generations, resume=args.resume)
    print("\n=== FINAL DARWIN + PAPER SUMMARY ===")
    print(json.dumps(summary["final_heldout_ablation"], indent=2))


if __name__ == "__main__":
    main()
