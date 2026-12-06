# Qwen4 vs Opus: proposed direct comparison

No direct Opus result is reported in this logbook. The math replay tests scheduling on archived Qwen4 samples with reference-answer acceptance. It cannot establish parity, or predict transfer to coding and tool use.

| Track | Pilot and primary score | Verification |
|---|---|---|
| Math | Fresh, disjoint set of competition problems; exact-answer accuracy | Candidate answer is fixed before scoring. Evaluate both an oracle-allocation diagnostic and a deployable arm in which answer selection never sees the reference. Use a harder set for any frontier-level claim; public [FrontierMath](https://epoch.ai/frontiermath) examples do not substitute for held-out access. |
| Functional coding | One pinned [LiveCodeBench](https://livecodebench.github.io/) release and date window; fraction passing all tests | Restrict to ordinary algorithmic tasks. Use the same hidden unit tests, language version, and resource limits; do not expose hidden-test outcomes to the deployed answer selector. Run candidate code with no network, no credentials, and bounded resources. A time window reduces contamination risk and does not prove absence of contamination. |
| Tool use | One frozen text-domain task manifest from [τ-bench](https://github.com/sierra-research/tau2-bench); fraction completing the intended state and action checks | Restrict to benign customer-service tasks with typed tools on simulated data. Pin task IDs, domain data, tool interface, user simulator, scoring, and seeds. Compare within the same benchmark release. |

Pin the exact model identifiers, quantization and serving settings, prompt templates, answer-selection rules and model-specific decoding limits. Compare single-attempt baselines first. Report accuracy separately by track, along with billed cost, wall time, output tokens as counted by each provider and any undisclosed reasoning-token costs. Use the same task IDs to estimate paired differences and uncertainty; identical token counts are a within-Qwen comparison and do not imply identical cost across providers or tokenizers.

Before opening the final evaluation, fix both a practical non-inferiority margin and a sample size per track. A small smoke run verifies access and grading, but cannot establish non-inferiority. Keep the final set separate from policy selection. Do not promote a policy that only improves when it is given reference-answer feedback unavailable in deployment.

This round used free CPU only. The next paid step requires both endpoints, an authorized spending path, and a short Qwen spot pilot with measured tokens and wall time before scaling. No local proxy score or analytical frontier projection substitutes for a direct comparison.
