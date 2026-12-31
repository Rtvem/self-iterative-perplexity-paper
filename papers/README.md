# Six studies of verified self-iteration and memory

> **Correction, December 31, 2026.** Archived Qwen4 math scores in papers 03 and 05 came from a grader that rejected correct answers followed by a closing `$`. See [paper 05](05-star/main.pdf), Section 3, and [log 23](../logbook/qwen4-token-replay/23-correction-notation-et-vote.md).

**New study 06 · [TurnLoRA: A Two-Dimensional Code for Reversible Memory in Frozen Language Models](06-turnlora/main.pdf)** · [LaTeX](06-turnlora/main.tex) · [Results section](06-turnlora/results.tex) · [Install and run](../turnlora/README.md) · [Evaluation](../audit/turnlora/). This independent extension studies request-local adapters on SmolLM2 and Qwen2.5. It distinguishes known-string reproduction from answering unseen memory questions and is not a chapter of the monograph.

## Original five companion articles

These English research drafts reorganize [the monograph](../main.pdf) by question. Each directory is independently compilable and contains the PDF, its LaTeX source and a local bibliography inside `main.tex`. The papers share analyses with the monograph; they do not represent independent replications, external peer review or a matched evaluation against proprietary systems.

| Article | Research question | Source in the monograph | Files |
|---|---|---|---|
| 01 · When Does Reward Predict Peak Accuracy? | When does the reward threshold locate a peak, and why can pooling prompts reverse the conclusion? | 4.1 and 4.6 | [PDF](01-dynamics/main.pdf) · [Source](01-dynamics/main.tex) |
| 02 · When Do Two Attempts Suffice? | Can aggregate labels guarantee progress even when questions differ in difficulty? | 4.2 and Appendix C | [PDF](02-verification/main.pdf) · [Source](02-verification/main.tex) · [Proofs](02-verification/minimax.tex) |
| 03 · Interference and Rank Loss in Adapter Merging | Which losses follow from conflicting tasks, and which from a rank constraint? | 4.3 and the adapter experiments | [PDF](03-merging/main.pdf) · [Source](03-merging/main.tex) |
| 04 · Trajectory Masks and Auxiliary Reward Sensitivity in Asynchronous GRPO | What does a trajectory mask control, and why can a small auxiliary reward still change an update? | 4.4 and 4.5 | [PDF](04-stability/main.pdf) · [Source](04-stability/main.tex) |
| 05 · What Does Shortest-Correct Self-Training Optimize? | Is the refreshed update a gradient, and how can training cost be separated from target weights? | Appendix D and the Qwen4 training logs | [PDF](05-star/main.pdf) · [Source](05-star/main.tex) · [Proofs](05-star/deadline.tex) |

The [full text](../PAPER_FULL.md) retains the systems discussion, calibration scenarios, implementation options and safety considerations. Only the monograph contains the complete original technical ledger. The two new proof files are included verbatim in both the corresponding article and the root LaTeX document. Edit those files once and rebuild both PDFs.

## Evidence and scope

- For the stopping and asynchronous-training diagnostics, see the [neural stress tests](../audit/nonconvex_measurements.json) and [Qwen4 rollout summary](../audit/qwen4_nvfp4_live_summary.json).
- For partial identification, see the [French derivation](../logbook/qwen4-token-replay/22-verificateur-deux-essais.md), [exact enumeration](../benchmarks/verifier_minimax_exact.py) and [mathematical example](../audit/verifier_minimax_exact.json). The example is not a Qwen4 run.
- For the [training and generation protocol](../logbook/qwen4-token-replay/13-qwen4-self-iterative-gradient-star-darwin.md), distinguish [measured generation results](../audit/qwen4-star-eval200-rtx/) from [weight-space comparisons](../audit/qwen4-star-eval200-rtx/r3ab_svd_ablation.json). The [weights manifest](../audit/github_release_weights_manifest.json) lists release files and hashes.
- For the proposed deadline bonus, see the [French derivation](../logbook/qwen4-token-replay/21-star-objectifs-sous-delai.md), [symbolic check](../benchmarks/star_deadline_theory.py) and [conditional cost calculations](../audit/star_deadline_theory.json). These are not training results for the proposed algorithm.

## Rebuild from the repository root

Use TeX Live with pdfLaTeX, BibTeX, Latin Modern, the LaTeX extra and science packages, and `latexmk`. Run the commands below from the repository root. For just one article, enter its directory and run the `latexmk` command there. No network or GPU is needed once the dependencies are installed.

```sh
set -e
python check_latex.py
latexmk -norc -pdf -halt-on-error -interaction=nonstopmode main.tex
for d in papers/[0-9][0-9]-*; do
  (cd "$d" && latexmk -norc -pdf -halt-on-error -interaction=nonstopmode main.tex)
done
```

For the two new checks, use Python 3.10 or later with SymPy. These commands regenerate the two JSON records from mathematical inputs and the archived training and evaluation ledgers. They do not regenerate paper figures or run a model.

```sh
python benchmarks/verifier_minimax_exact.py
python benchmarks/star_deadline_theory.py
```
