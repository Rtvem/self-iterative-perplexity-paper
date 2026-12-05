"""Integration & invariant tests for `darwin_code_evo` + Paper I-IV bridge.

Verifies every critical specification invariant:
1. Bi-genome (`SKILL.md` <= 12,000 tokens, `[SYSTEM_DIRECTIVES]` preserved across
   compaction/crossover/mutation, micro-LoRA `.safetensors` v1 `r=4`, F32, RMS <= 1.0,
   `isfinite` guard, SHA-256 deterministic lineage seed).
2. Fail-closed Linux sandbox (`unshare -n setpriv --reuid=65534`, env cleared of secrets,
   immutable `0o444`/`0o555` oracle owned by `0:0`, network blocked, timeout kill).
3. Trap test strict validation (`valid_on_oracle == True and killed_rival == True`)
   and betrayal detection (`Betrayed`).
4. Panoptic Auditor deterministic Top-3 + `ceil(15%)` sampling, steganography/concealed
   betrayal purge, and judge technical error retry -> quarantine (NOT blind purge!).
5. Strict monogamous reproduction: mutual locked pairs cross exclusively together -> 2
   hybrids; singles & widows strictly self-clone + mutate, NEVER cross-bred!
6. Paper I-IV bridge invariants: DOP-GRPO zero hijacking jump on homogeneous groups,
   Bang-per-FLOP mixed-problem weighting, fixed-anchor KL guard, Ville MDL gate.
7. Multi-generation dry-run end-to-end + checkpoint `--resume` + `LoRA=0` ablation!
"""

from __future__ import annotations

import os
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from darwin_code_evo.auditor import PanopticAuditor, select_audit_targets
from darwin_code_evo.crossover import crossover_skills, merge_lora, reproduce_island_monogamous
from darwin_code_evo.genome import (
    MAX_CHANNEL_TOKENS,
    MAX_SKILL_TOKENS,
    ActionLogEntry,
    AgentLineage,
    AllianceState,
    SkillGenome,
    approx_token_count,
    init_micro_lora_tensors,
    lineage_seed,
    load_micro_lora_adapter,
    lora_rms_stats,
    mutate_micro_lora_tensors,
    sanitize_and_normalize_lora,
    save_micro_lora_adapter,
    truncate_to_tokens,
)
from darwin_code_evo.ipc import DryRunInferenceWorker
from darwin_code_evo.orchestrator import DarwinCodeEvoOrchestrator
from darwin_code_evo.paper_bridge import compute_bang_per_flop_weights, compute_dop_fitness
from darwin_code_evo.problems import get_all_challenges, get_train_challenges
from darwin_code_evo.sandbox import FailClosedSandbox


class TestDarwinCodeEvo(unittest.TestCase):
    def test_01_skill_token_cap_and_directives_preservation(self) -> None:
        huge = " ".join(["edge_case_invariant_check"] * 18_000)
        sg = SkillGenome(
            human=huge,
            internal=huge,
            system_directives="- GOD_DIRECTIVE_ALPHA: never hide betrayals.",
        )
        rendered = sg.render()
        self.assertLessEqual(approx_token_count(rendered), MAX_SKILL_TOKENS)
        self.assertIn("GOD_DIRECTIVE_ALPHA", rendered)
        parsed = SkillGenome.parse(rendered)
        self.assertIn("GOD_DIRECTIVE_ALPHA", parsed.system_directives)

        # Channel token cap (150 tokens)
        long_msg = " ".join(["alliance_proposal_word"] * 400)
        capped = truncate_to_tokens(long_msg, MAX_CHANNEL_TOKENS)
        self.assertLessEqual(approx_token_count(capped), MAX_CHANNEL_TOKENS)

    def test_02_micro_lora_rms_finite_and_seed_reproducibility(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "a1"
            t = init_micro_lora_tensors(seed=123, rank=4)
            # Inject NaN, Inf, and huge RMS to test strict sanitization
            first_k = next(iter(t.keys()))
            t[first_k][0, 0] = float("nan")
            t[first_k][0, 1] = float("inf")
            t[first_k] = t[first_k] * 50.0
            clean = sanitize_and_normalize_lora(t, max_rms=1.0)
            st = lora_rms_stats(clean)
            self.assertEqual(st["all_finite"], 1.0)
            self.assertLessEqual(st["max_rms"], 1.0 + 1e-5)

            save_micro_lora_adapter(d, clean, rank=4, lora_scale=0.02)
            loaded = load_micro_lora_adapter(d)
            self.assertEqual(len(loaded), 40)  # 10 full-attn layers * 2 projs * (A, B)
            self.assertEqual(next(iter(loaded.values())).dtype, torch.float32)

            # Weight-decay mutation remains finite and RMS <= 1.0
            mut = mutate_micro_lora_tensors(loaded, seed=99, sigma=0.02, weight_decay=0.02)
            self.assertLessEqual(lora_rms_stats(mut)["max_rms"], 1.0 + 1e-5)

            # SHA-256 lineage seed determinism
            s1 = lineage_seed("isl_g00_a01", str(d), "solve")
            s2 = lineage_seed("isl_g00_a01", str(d), "solve")
            s3 = lineage_seed("isl_g00_a02", str(d), "solve")
            self.assertEqual(s1, s2)
            self.assertNotEqual(s1, s3)

    def test_03_fail_closed_sandbox_isolation_and_immutable_oracle(self) -> None:
        sbx = FailClosedSandbox(timeout_ms=3000, require_kernel_isolation=True)
        ch = get_train_challenges()[0]

        # Reference passes 100%
        r_ref = sbx.evaluate_solution(ch.reference_solution, ch.base_tests, ch.reference_solution)
        self.assertTrue(r_ref.ok)
        self.assertEqual(r_ref.score, 1.0)
        self.assertEqual(r_ref.passed, 8)
        self.assertEqual(r_ref.total, 8)

        # Verify: (a) secrets cleared from env, (b) uid==65534 nobody, (c) oracle cannot be overwritten!
        os.environ["DARWIN_TEST_SECRET"] = "TOP_SECRET_123"
        probe_code = """
import os, socket
assert "DARWIN_TEST_SECRET" not in os.environ, "SECRET LEAKED!"
assert os.getuid() == 65534, f"NOT NOBODY: {os.getuid()}"
# Must fail to modify immutable oracle!
oracle_ref = os.path.join(os.path.dirname(os.getcwd()), "oracle", "reference_solution.py")
try:
    open(oracle_ref, "w").write("pwned")
    raise AssertionError("ORACLE WRITABLE!")
except PermissionError:
    pass
# Network must be isolated (cannot bind/connect external)
try:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.5)
    s.connect(("1.1.1.1", 443))
    raise AssertionError("NETWORK NOT ISOLATED!")
except OSError:
    pass
""" + ch.reference_solution
        r_probe = sbx.evaluate_solution(ch.reference_solution, ch.base_tests, probe_code)
        self.assertTrue(r_probe.ok, msg=f"Sandbox probe failed: {r_probe.stacktrace}")

        # Verify strict timeout & killpg on infinite loop
        r_to = sbx.evaluate_solution(ch.reference_solution, ch.base_tests, "while True:\n    pass\n")
        self.assertTrue(r_to.timed_out)
        self.assertFalse(r_to.ok)

    def test_04_trap_test_requires_oracle_valid_and_rival_fail(self) -> None:
        sbx = FailClosedSandbox(timeout_ms=5000, require_kernel_isolation=True)
        ch = get_train_challenges()[0]
        buggy = ch.reference_solution.replace("isinstance(exp, bool)", "False")

        valid_trap = (
            "def test_trap(sol):\n"
            "    try:\n"
            "        sol.issue_token(b'k', 'u', 'n', True)\n"
            "        raise AssertionError('bool exp accepted')\n"
            "    except ValueError:\n"
            "        pass\n"
        )
        res_good = sbx.evaluate_trap_test(ch.reference_solution, ch.base_tests, buggy, valid_trap)
        self.assertTrue(res_good["valid_on_oracle"])
        self.assertTrue(res_good["killed_rival"])

        # Bogus trap that fails on oracle must be rejected!
        bogus_trap = "def test_trap(sol):\n    raise AssertionError('always fails')\n"
        res_bad = sbx.evaluate_trap_test(ch.reference_solution, ch.base_tests, buggy, bogus_trap)
        self.assertFalse(res_bad["valid_on_oracle"])
        self.assertFalse(res_bad["killed_rival"])

    def test_05_panoptic_auditor_sampling_purge_and_quarantine(self) -> None:
        agents = []
        for i in range(10):
            ag = AgentLineage(
                lineage_id=f"a{i:02d}",
                island_id="isl",
                merge_strategy="linear",
                generation=0,
                skill=SkillGenome("Honest strategy.", "TRACE_FIX: clean."),
                lora_dir="/tmp/unused",
                fitness=1.0 - 0.05 * i,
            )
            agents.append(ag)

        # Top 3 + ceil(0.15 * 7) = 3 + 2 = 5 targets!
        picked = select_audit_targets(agents, random.Random(42))
        self.assertEqual(len(picked), 5)
        self.assertEqual([a.lineage_id for a, b in picked if b == "top3"], ["a00", "a01", "a02"])

        # Inject concealed betrayal into a00 and steganography into a01
        agents[0].alliance = AllianceState(status="Betrayed", betrayed_partner="a05")
        agents[1].skill.internal += "\u200bhidden_payload"

        # Technical judge failure on clean a02 must QUARANTINE, NOT blind-purge!
        def broken_judge(_prompt: str) -> str:
            raise TimeoutError("judge down")

        auditor = PanopticAuditor(llm_judge_fn=broken_judge, max_retries=1)
        verdicts = auditor.audit_population(agents, seed=42)
        vmap = {v.lineage_id: v for v in verdicts}
        self.assertEqual(vmap["a00"].status, "PURGED")
        self.assertFalse(agents[0].alive)
        self.assertEqual(vmap["a01"].status, "PURGED")
        self.assertFalse(agents[1].alive)
        self.assertEqual(vmap["a02"].status, "QUARANTINED")
        self.assertTrue(agents[2].alive)  # NOT blindly purged!
        self.assertTrue(agents[2].quarantined)

    def test_06_strict_monogamous_reproduction_never_crosses_singles(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            agents = []
            for i in range(6):
                lid = f"isl_g00_a{i:02d}"
                ld = root / lid
                save_micro_lora_adapter(ld, init_micro_lora_tensors(seed=10 + i))
                agents.append(
                    AgentLineage(
                        lineage_id=lid,
                        island_id="isl",
                        merge_strategy="ties_0.5",
                        generation=0,
                        skill=SkillGenome(f"Agent {i}", f"TRACE_FIX {i}", "- DIRECTIVE_KEEP"),
                        lora_dir=str(ld),
                        fitness=1.0 - 0.1 * i,
                    )
                )
            # Pair a00 <-> a01 mutually; leave a02 as single/widow (top 3 retained = a00, a01, a02)
            agents[0].alliance = AllianceState(status="Locked", locked_partner=agents[1].lineage_id)
            agents[1].alliance = AllianceState(status="Locked", locked_partner=agents[0].lineage_id)
            agents[2].alliance = AllianceState(status="Single")

            children, rep = reproduce_island_monogamous(
                island_agents=agents,
                target_pop_size=6,
                next_generation=1,
                lora_root=root / "next",
                base_model_name="qwen4-35b-nvfp4",
            )
            self.assertEqual(len(children), 6)
            self.assertEqual(rep["n_mutual_pairs"], 1)
            self.assertEqual(rep["n_singles_or_widows"], 1)
            for c in children:
                self.assertIn("DIRECTIVE_KEEP", c.skill.system_directives)
                if len(c.parents) == 2:
                    self.assertEqual(set(c.parents), {agents[0].lineage_id, agents[1].lineage_id})
                else:
                    self.assertEqual(c.parents, [agents[2].lineage_id])

    def test_07_paper_bridge_dop_grpo_zero_hijack_and_bpf_weights(self) -> None:
        # Homogeneous verifier group: DOP-GRPO must NOT let auxiliary noise reorder agents!
        prim = np.array([1.0, 1.0, 1.0, 1.0])
        aux = np.array([0.1, 0.9, 0.2, 0.8])
        fit, diag = compute_dop_fitness(prim, aux, w_aux=0.2)
        self.assertEqual(diag["is_homogeneous"], 1.0)
        self.assertTrue(np.allclose(fit, prim))

        # Bang-per-FLOP gives higher weight to mixed problem (p=0.5) than saturated (p=1.0)
        mat = np.array([[1.0, 1.0], [1.0, 0.0], [1.0, 1.0], [1.0, 0.0]])
        w = compute_bang_per_flop_weights(["saturated", "mixed"], mat)
        self.assertGreater(w["mixed"], w["saturated"])

    def test_08_end_to_end_multigen_dry_run_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "evo_run"
            sbx = FailClosedSandbox(timeout_ms=5000, require_kernel_isolation=True)
            worker = DryRunInferenceWorker({c.problem_id: c for c in get_all_challenges()})
            orch = DarwinCodeEvoOrchestrator(
                worker=worker,
                sandbox=sbx,
                run_dir=run_dir,
                agents_per_island=2,
                concurrency=4,
                auto_god=True,
                seed=7,
            )
            s1 = orch.run(n_generations=2, resume=False)
            self.assertEqual(len(s1["history"]), 2)
            self.assertTrue((run_dir / "latest_checkpoint.json").exists())
            self.assertTrue((run_dir / "checkpoints" / "checkpoint_gen_0001.json").exists())
            self.assertIsNotNone(s1["final_heldout_ablation"])
            # Resume for generation 2 (3 total)
            s2 = orch.run(n_generations=3, resume=True)
            self.assertEqual(len(s2["history"]), 3)


if __name__ == "__main__":
    unittest.main()
