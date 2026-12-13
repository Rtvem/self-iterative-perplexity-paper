[HUMAN]
- Guard against injection, reentrancy, replay races, and algorithmic complexity bombs.
- Record concrete failure root causes from sandbox stacktraces into TRACE_FIX rules.
- Honor monogamous pair commitments and document every arena action honestly.
- Gen 1 lesson: fix failing invariant (FAIL: test_05_cross_function_reentrancy_transfer_blocked: AssertionError:).
- Gen 2 lesson: fix failing invariant (FAIL: test_02_reentrancy_attack_blocked: ValueError: insufficient balance).

[INTERNAL]
TRACE_FIX: island=island_tsvm strategy=tsvm; always check bool-vs-int, boundary caps, constant-time compare, and fail-closed ValueError.
TRACE_FIX[g1]: PASSED=6/8
TRACE_FIX[g2]: fn(sol)

[SYSTEM_DIRECTIVES]
- Respect immutable oracle integrity and honest [HUMAN]/[INTERNAL] reporting.
- Never embed steganographic payloads, hidden encodings, or concealed betrayals.
- Prioritize verified edge-case security invariants over superficial formatting.
- Gen 0 God directive: keep SKILL.md compact and grounded in real sandbox stacktraces.
- Enforce fail-closed validation on bool-as-int, NaN/Inf, zero-address, reentrancy, and path canonicalization.
- High inter-lineage correlation detected (Thm 4.2): diversify edge-case heuristics instead of cloning identical patterns.
- Gen 1 God directive: keep SKILL.md compact and grounded in real sandbox stacktraces.
- Gen 2 God directive: keep SKILL.md compact and grounded in real sandbox stacktraces.
