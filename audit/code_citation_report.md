---
qualia: writeup
---

# Code, numerical reporting, and citation audit

The four-paper audit compared selected published numbers with the saved JSON ledgers, checked bibliography metadata against primary records, and reproduced three numerical defects with independent oracles. It did not establish the validity of every theorem, the provenance of live telemetry, or whether each cited work supports the claim it accompanies. No BibTeX entry was changed. Run [`code_citation_audit.py`](code_citation_audit.py) for the executable checks.

## Numerical reporting and offline reproduction

| Paper | Saved ledger | Fields | Scope |
| --- | --- | ---: | --- |
| I | `verified_tables.json` | 48 | Perplexity Paradox, asynchronous bands and breaker, Goodhart peak, and Darwin KL and length values in LaTeX, root README, and `PAPER_FULL.md` |
| II | `sleep_self_improvement/experiments/verified_results.json` | 98 | Finite-sample threshold and Youden tables, Wake deadline, and starved MLE error in the README |
| III | `conversational_continual_learning/experiments/verified_results.json` | 96 | Final and per-session benchmark tables, README benchmark, and FG-CSD caption |
| IV | `compute_optimal_self_iteration/experiments/verified_results.json` | 141 | Stop-on-Signal Monte Carlo, controller benchmark tables, README benchmark, and lifecycle and savings captions |

The audit uses a half-unit tolerance at the printed decimal precision and recomputes selected percentage savings from the JSON denominators. The selected numeric fields reconcile at the printed precision. [[claim:C-b408df8ee536]]

**Units and limits:** Paper I's appendix calls `37.108343` a generic cross-entropy ratio; its Perplexity Paradox figure caption calls `37.11x` the divergence in generic cross-entropy. The saved field `ppl_gen_ratio_final` is the **perplexity ratio** `exp(delta H)`; the underlying cross-entropy change is `ln(37.108343)`, approximately 3.614 nats. The root README and `PAPER_FULL.md` also label `0.250034` as `A_0` in their headline entries. `A_0 = 0.25`; `0.250034` is the finite-step verified perplexity ratio, whose limit is `0.25`. Change the wording in a coordinated manuscript pass; the numeric observations can stay. [[claim:C-b408df8ee536]]

Fresh-process tests explicitly blocked SymPy before importing each verifier and did not call `main()`. Paper I (`verify_theorems.py`), III, and IV stop before numerical work with `ModuleNotFoundError`; II imports without SymPy. The root requirements already declare SymPy. A numerical-only mode would need to mark symbolic checks as skipped rather than report full verification. The unittest and LaTeX structural checks are distinct from full symbolic verification, TeX compilation, or GPU experiments. [[claim:C-b408df8ee536]]

## Reproduced and repaired defects

| Check | Before | Independent invariant and repair |
| --- | --- | --- |
| `toolkit/adaptive_ttc_scheduler.py`: capped rollout expectation | At `K=1000, a=1.00000000011, b=100`, the closed form gave `239.104070279`; at `K=10, a=0.7, b=1e16`, it gave approximately `2.08e44`. | A 50-digit survival sum gives `240.244899141` and approximately `10`. Sum survival probabilities directly for `K <= 4096`. The large-cap closed form is unchanged, so extreme large-cap conditioning remains outside this regression guarantee. |
| `toolkit/fixed_anchor_kl.py`: unsampled `k3` fallback | Swapped binary logits `(0,-50)` and `(-50,0)` gave `19.0000000021` nats instead of `50` nats. | The exact KL is `50 tanh(25)`. Use the exact reverse KL when samples are absent. Sampled `k3` still clips log ratios and is now documented as biased when the clip is active. |
| `sleep_self_improvement/src/lambertw_theory.py`: rare-acceptance drift | With per-module acceptance probability `1e-15` and no draws, returned `0.499600361` instead of `0.5`. | Zero draws must return the Jeffreys prior mean; for one draw the exact reciprocal-count factor is `1-q/2`. Use `log1p` and `expm1` and the continuous limit at `q=0`. This fixes evaluation under the stated sampling law, not the verifier assumptions needed for that law. |

Table: Independent oracles and regression cases. [[claim:C-b408df8ee536]]

Paper I toolkit and test references now distinguish calibration items in `tab:excluded_known` from the six core theorems. TTC and soundness/crossover/cascade claims map to 4.2, Fisher consolidation to 4.3, async RL to 4.4, DOP-GRPO to 4.5, and Goodhart and damped anchoring to 4.6. Paper IV points recursive collapse to exclusion items 1-2 and the Perplexity Paradox to 4.1. The notebook retained its filename and code behavior; its human-readable references changed, and old output dictionary keys were preserved for compatibility. No model weights were loaded.

## Citation metadata

The arXiv Atom comparison resolved all 62 distinct identifiers, covering 88 BibTeX occurrences across the four bibliographies. It checks case/punctuation-normalized titles, ordered authors (including valid truncated author prefixes), and first submission years. It returned 61 strict matches and 27 occurrences requiring manual interpretation. The eight contemporary records without arXiv IDs were checked against primary records as well; shared entries below list all affected papers. [[claim:C-b408df8ee536]]

### Named recent sources and non-arXiv records

| Key | Paper(s) | Primary record | Verdict |
| --- | --- | --- | --- |
| `anthropic2026fable52` | I | [Anthropic launch, 9 Nov 2026](https://www.anthropic.com/claude-fable-and-mythos-5-2); [system card](https://www.anthropic.com/document/claude-fable-5-2-mythos-5-2-system-card) | Launch exists. The BibTeX subtitle “Capabilities, Context Scaling, and Benchmark Evaluations” is not the launch title; cite the exact title and link for the launch or the system card. |
| `whitecircle2026halo` | I | [Halo v1.3.0 release](https://github.com/whitecircle/halo/releases/tag/v1.3.0) | Release exists. The entry is a descriptive project title; pin the tag for version-specific claims. |
| `marek2026scorecentering` | I | [2609.20807](https://arxiv.org/abs/2609.20807) | “Score Centering Stabilizes Off-policy Reinforcement Learning,” Martin Marek and Max Ryabinin, 2026; matches. |
| `behrouz2026sleep` | II, III, IV | [2606.03979](https://arxiv.org/abs/2606.03979) | “Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories,” Ali Behrouz, Farnoosh Hashemi, Adel Javanmard, Vahab Mirrokni, 2026; matches. |
| `behrouz2025nested` | II, III | [2512.24695](https://arxiv.org/abs/2512.24695) | “Nested Learning: The Illusion of Deep Learning Architectures,” Ali Behrouz, Meisam Razaviyayn, Peilin Zhong, Vahab Mirrokni, NeurIPS 2025; matches. |
| `zheng2026dreamrsi` | II | [2609.14858](https://arxiv.org/abs/2609.14858) | “Dream-RSI: Recursive Self-Improvement through Evolving Worlds,” Tong Zheng et al., 2026; the eight listed authors are an ordered prefix. |
| `yu2026sim` | II | [2611.18856](https://arxiv.org/abs/2611.18856) | “Self-Improvement Memory Enables Continual Recursive Self-Improvement,” Xin Yu et al., 2026; all ten names match. |
| `cai2026curriculum` | II | [2606.22317](https://arxiv.org/abs/2606.22317) | “Curriculum Reinforcement Learning Can Incentivize Reasoning Capacity in LLMs Beyond the Base Model,” Pengxiang Cai et al., 2026; all six names match. |
| `sonoda2026hierarchical` | II | [2602.10512](https://arxiv.org/abs/2602.10512) | “Exponential Sample Complexity Separation between Flat and Hierarchical Agentic Theorem Provers,” Sho Sonoda, Shunta Akiyama, Yuya Uezato, 2026; matches. |
| `shenfeld2026sdft` | III, IV | [2601.19897](https://arxiv.org/abs/2601.19897) | “Self-Distillation Enables Continual Learning,” Idan Shenfeld, Mehul Damani, Jonas Hu*botter, Pulkit Agrawal, 2026; matches. |
| `ye2026opcd` | III | [2602.12275](https://arxiv.org/abs/2602.12275) | “On-Policy Context Distillation for Language Models,” Tianzhu Ye, Li Dong, Xun Wu, Shaohan Huang, Furu Wei, 2026; matches. |
| `shapira2026sycophancy` | III | [2602.01002](https://arxiv.org/abs/2602.01002) | “How RLHF Amplifies Sycophancy,” Itai Shapira, Gerdus Benad&egrave;, Ariel D. Procaccia, ICML 2026; matches. |
| `kim2026sdftdegrade` | III | [2603.24472](https://arxiv.org/abs/2603.24472) | “Why Does Self-Distillation (Sometimes) Degrade the Reasoning Capability of LLMs?”, Jeonghye Kim et al., 2026; all eight names match. |
| `walder2025pkpo` | IV | [NeurIPS 2025 spotlight](https://neurips.cc/virtual/2025/poster/117623); [2505.15201](https://arxiv.org/abs/2505.15201) | Title and year match. NeurIPS credits Christian Walder and Deep Tejas Karkhanis as in BibTeX; arXiv shortens the second name to Deep Karkhanis. |
| `shumailov2024nature` | I, II, III, IV | [Nature 631:755-759](https://www.nature.com/articles/s41586-024-07566-y) | Title, authors, venue, pages and 2024 publication year match. |
| `openai2024o1` | I | [OpenAI, 12 Sep 2024](https://openai.com/index/learning-to-reason-with-llms/) | “Learning to reason with LLMs” exists. The entry is for the release post, not the December o1 System Card. |

### Other machine-flagged records

| Key | Paper(s) | Primary record | Difference and disposition |
| --- | --- | --- | --- |
| `bai2022constitutional` | I | [2212.08073](https://arxiv.org/abs/2212.08073) | `Bai and Kaplan and others` omits intervening authors. Author #2 is Saurav Kadavath and Kaplan is last. |
| `deepseek2025r1` | I | [2501.12948](https://arxiv.org/abs/2501.12948) | `DeepSeek-AI` is the first corporate author; the entry omits all named individual contributors. |
| `zhao2025absolutezero` | I, IV | [2505.03335](https://arxiv.org/abs/2505.03335) | I jumps from Andrew Zhao to last author Gao Huang. IV skips the second Yang Yue after Quentin Xu in the current arXiv metadata. Check the intended version before reproducing or removing the repeated name. |
| `chen2025reasoning` | I | [2505.05410](https://arxiv.org/abs/2505.05410) | `Chen and Perez and others` omits intervening authors. Author #2 is Joe Benton and Perez is last. |
| `yue2025rlvr` | I, II, IV | [2504.13837](https://arxiv.org/abs/2504.13837) | Current arXiv lists a second Yang Yue after Zhaokai Wang and before Shiji Song, absent in all three entries. Check the intended version. |
| `yu2025dapo` | I, IV | [2503.14476](https://arxiv.org/abs/2503.14476) | Both entries omit Weinan Dai, author #7, between Yu Yue and Tiantian Fan. |
| `singh2023restem` | II, IV | [2312.06585](https://arxiv.org/abs/2312.06585) | Both entries omit Xavier Garcia, author #6, between Piyush Patil and Peter J. Liu. I's first-author truncation passes. |
| `sun2025solververifier` | II | [2507.00075](https://arxiv.org/abs/2507.00075) | Omits Xin Liu between Zhen Zhang and Jiaye Teng. |
| `bertrand2024stability` | I | [2310.00429](https://arxiv.org/abs/2310.00429) | 2023 preprint vs. 2024 proceedings year. |
| `nguyen2024minp` | I | [2407.01082](https://arxiv.org/abs/2407.01082) | 2024 preprint vs. ICLR 2025 entry. |
| `lin2024awq` | I | [2306.00978](https://arxiv.org/abs/2306.00978) | 2023 preprint vs. 2024 proceedings year. |
| `gao2023scaling` | I | [2210.10760](https://arxiv.org/abs/2210.10760) | 2022 preprint vs. 2023 proceedings year. |
| `behrouz2025titans` | II, III | [2501.00663](https://arxiv.org/abs/2501.00663), [NeurIPS 2025](https://openreview.net/forum?id=8GjSf9Rh7Z) | Atom first date falls in 2024; the identifier and conference record are 2025. Cite proceedings if using 2025. |
| `agarwal2024gkd` | II, III | [2306.13649](https://arxiv.org/abs/2306.13649) | 2023 preprint vs. 2024 proceedings year. |
| `sharma2024sycophancy` | III | [2310.13548](https://arxiv.org/abs/2310.13548) | 2023 preprint vs. 2024 proceedings year. |
| `ramdas2023safestats` | III | [2210.01948](https://arxiv.org/abs/2210.01948) | 2022 preprint vs. 2023 journal year. |
| `hu2022lora` | III, IV | [2106.09685](https://arxiv.org/abs/2106.09685) | 2021 preprint vs. ICLR 2022 entry. |
| `sardana2024beyond` | IV | [2401.00448](https://arxiv.org/abs/2401.00448), [ICML 2024](https://openreview.net/forum?id=0bmXrtTDUu) | Atom first date falls in 2023; the local entry calls it a 2024 preprint. Cite proceedings or disambiguate the arXiv date. |

The script prints all arXiv-linked rows with the primary metadata. Do not mechanically replace an ordered publication author list with a preprint author list, or use arXiv submission year as the publication year.

## Reproduction

Run from the repository root. This audit does not call the experiment generators, which rewrite figures and JSON rather than providing a help-only path.

```powershell
$env:PYTHONUTF8 = '1'
python audit/code_citation_audit.py --suites

# Optional: get the current primary metadata feed.
$ids = ((rg -N -I -g 'references.bib' -o 'arXiv:[0-9.]+') | ForEach-Object { $_.Substring(6) } | Sort-Object -Unique) -join ','
Invoke-WebRequest -UseBasicParsing "https://export.arxiv.org/api/query?id_list=$ids&max_results=100" -OutFile "$env:TEMP/paper-audit-arxiv.xml"
python audit/code_citation_audit.py --arxiv-xml "$env:TEMP/paper-audit-arxiv.xml"
```
