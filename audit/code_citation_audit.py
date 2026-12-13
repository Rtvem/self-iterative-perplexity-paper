#!/usr/bin/env python3
"""Audit checked-in numbers and metadata without regenerating paper outputs."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPERS = {'I': '', 'II': 'sleep_self_improvement',
          'III': 'conversational_continual_learning', 'IV': 'compute_optimal_self_iteration'}
TASK = 'T-bfddd8641cca'
SCRIPT = 'self-iterative-perplexity-paper-main/audit/code_citation_audit.py'
NUM = re.compile(r'(?<![\w.])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?')


def read(path):
    return (ROOT / path).read_text(encoding='utf-8-sig')


def values(row, fields):
    return [row[k] for k in fields.split()]


def select(rows, key, target):
    return next(row for row in rows if row[key] == target)


def tex_rows(text, label):
    section = text.split(r'\label{tab:' + label + '}', 1)[1].split(r'\end{tabular}', 1)[0]
    return [line.split('&') for line in section.split(r'\midrule', 1)[1].splitlines()
            if line.rstrip().endswith('\\\\')]


def row_numbers(cells):
    return NUM.findall(' '.join(cells).replace('{,}', '').replace(',', ''))


@dataclass
class Ledger:
    checked: int = 0
    mismatches: list | None = None

    def __post_init__(self):
        self.mismatches = []

    def check_row(self, location, display, expected):
        if len(display) != len(expected):
            raise ValueError(f'{location}: {len(display)} values vs {len(expected)} fields: {display}')
        for col, (shown, raw) in enumerate(zip(display, expected), 1):
            self.checked += 1
            shown_num = Decimal(shown)
            quantum = Decimal(1).scaleb(shown_num.as_tuple().exponent)
            if abs(Decimal(str(raw)) - shown_num) > quantum / 2 + Decimal('1e-14'):
                self.mismatches.append(f'{location} value {col}: printed {shown}, JSON {raw}')

    def check_line(self, text, location, anchor, displayed_patterns):
        lines = [line for line in text.splitlines() if anchor in line]
        if len(lines) != 1:
            raise ValueError(f'{location}: expected one line containing {anchor!r}; got {len(lines)}')
        for field, pattern, raw in displayed_patterns:
            match = re.search(pattern, lines[0])
            if match is None:
                self.checked += 1
                self.mismatches.append(f'{location} {field}: pattern absent on anchor line: {pattern}')
            else:
                self.check_row(f'{location} {field}', [match[1]], [raw])


def audit_numeric(paper):
    folder = PAPERS[paper]
    tex = read(f'{folder}/paper/main.tex' if folder else 'main.tex')
    data = json.loads(read(f'{folder}/experiments/verified_results.json' if folder else 'verified_tables.json'))
    docs = {'LaTeX': tex, 'README': read(f'{folder}/README.md' if folder else 'README.md')}
    audit = Ledger()
    if paper == 'I':
        audit_paper_i(audit, data, {**docs, 'PAPER_FULL': read('PAPER_FULL.md')})
    elif paper == 'II':
        grid = data['finite_sample_grid']
        indices = [grid['ratios'].index(r) for r in (0.85, 0.95, 1.0, 1.05, 1.2)]
        for line in tex_rows(tex, 'finite_sample'):
            numbers = row_numbers(line)
            row = select(grid['rows'], 'w', float(numbers[0]))
            audit.check_row(f'finite_sample w={numbers[0]}', numbers,
                            values(row, 'w N_exact N_asymp') + [row['collapse_probs'][i] for i in indices])
        for line in tex_rows(tex, 'youden_grpo'):
            numbers = row_numbers(line)
            row = select(data['youden_sweep']['sweep'], 'tau', float(numbers[0]))
            audit.check_row(f'youden_grpo tau={numbers[0]}', numbers, values(row,
                            'tau alpha beta_fp w J N_crit_exact emp_collapse_rate_at_N emp_median_err_at_N'))
    elif paper == 'III':
        trial = data['prop5']
        fields = 'new_skill_acc old_skill_retention ood_deliberation_acc sycophancy_rejection_rate intelligence_score net_intelligence_gain'
        for line in tex_rows(tex, 'benchmark_final'):
            key = re.search(r'\\texttt\{(.*?)\}', line[0])[1].replace(r'\_', '_')
            audit.check_row(f'benchmark_final {key}', row_numbers(line[1:]), values(trial[key], fields))
        for line in tex_rows(tex, 'session_traj'):
            numbers = row_numbers(line)
            row = select(trial['per_session_curves'], 'session', int(numbers[0]))
            expected = [row['session'], row['turns_seen']] + [row[k]['intelligence_score'] for k in
                        ('static_base', 'naive_online_sft', 'ungated_opcd', 'converse_cl')]
            audit.check_row(f'session_traj {row["session"]}', numbers, expected + values(row['converse_cl'],
                            'new_skill_acc old_skill_retention ood_deliberation_acc'))
        for key in ('static_base', 'naive_online_sft', 'ungated_opcd', 'converse_cl'):
            row = next(line for line in docs['README'].splitlines() if line.startswith('|') and f'`{key}`' in line)
            numbers = row_numbers(row.split('|')[2:])
            audit.check_row(f'README {key}', numbers, values(trial[key], fields.split(' intelligence_score')[0] +
                            ' net_intelligence_gain intelligence_score'))
    elif paper == 'IV':
        for line in tex_rows(tex, 'thm2_mc'):
            numbers = row_numbers(line)
            row = select(data['thm2']['mc_rows'], 'p', float(numbers[0]))
            err = max(row['rel_err_tau'], row['rel_err_var'], abs(row['emp_g_pair'] - 1),
                      abs(row['emp_g_rloo'] / row['theo_g_rloo'] - 1)) * 100
            audit.check_row(f'thm2_mc p={row["p"]}', numbers, values(row,
                            'p theo_tau emp_tau emp_g_pair theo_g_rloo emp_g_rloo theo_var_pair emp_var_pair') + [err])
        methods = data['prop5']['benchmark']['methods']
        fields = 'easy_pass1 hard_pass1 hard_pass32 comp_pass1 overall_pass1 train_compute total_lifecycle_compute_q50k'
        for line in tex_rows(tex, 'prop5_bench'):
            key = re.search(r'\\texttt\{(.*?)\}', line[0])[1].replace(r'\_', '_')
            audit.check_row(f'prop5_bench {key}', row_numbers(line[1:]), values(methods[key], fields))
            row = next(line for line in docs['README'].splitlines() if line.startswith('|') and f'`{key}`' in line)
            audit.check_row(f'README {key}', row_numbers(row.split('|')[2:])[:7], values(methods[key], fields))
    audit_headlines(audit, paper, data, docs)
    return audit


def audit_headlines(audit, paper, data, docs):
    if paper == 'II':
        starved = data['mle_vs_grpo']['regimes']['starved_N32']
        audit.check_line(docs['README'], 'README Proposition 4', 'trades uniform MLE collapse',
                         [('MLE error', r'MLE collapse \(`([.\d]+)`', starved['mle_final'])])
        audit.check_line(docs['LaTeX'], 'LaTeX wake paragraph', 'Under pairwise interference',
                         [('wake deadline', r'=\s*([.\d]+)\$ \(\$0\.065', data['interference_sleep']['L_wake_theory'])])
    elif paper == 'III':
        c = data['thm3']['canonical']
        audit.check_line(docs['LaTeX'], 'LaTeX FG-CSD caption', 'naive OPCD collapses below the frozen base', [
            ('base OOD', r'\$([.\d]+) \\to', c['ood_acc_base']),
            ('naive OOD', r'\\to ([.\d]+)\$', c['ood_acc_naive']),
            ('gated OOD', r'achieves \$([.\d]+)\$', c['ood_acc_fg'])])
    elif paper == 'IV':
        t = data['thm4']
        audit.check_line(docs['LaTeX'], 'LaTeX lifecycle caption', 'Quasiconvex lifecycle U-curves', [
            ('Q critical', r'Q_\{\\mathrm\{crit\}\} = ([.\d]+)', t['q_crit']),
            ('tail slope', r'empirical tail slope \$([-\.\d]+)', t['asymptotic_slope']),
            ('Q break-even', r'Q_\{\\mathrm\{beat\}\} = ([.\d]+)', t['breakeven']['q_beat']),
            ('asymptotic savings (%)', r'([.\d]+)\\%\$ asymptotic savings', 100*t['breakeven']['asym_savings'])])
        m = data['prop5']['benchmark']['methods']
        cost = lambda key: m[key]['total_lifecycle_compute_q50k']
        for doc, line in [('LaTeX', 'Log-scale lifecycle compute breakdown'), ('README', 'Central-FD policy gradient check')]:
            suffix = r'\\%' if doc == 'LaTeX' else '%'
            audit.check_line(docs[doc], doc + ' benchmark savings', line, [
                ('vs static large (%)', r'([.\d]+)' + suffix + (r'\$ savings for' if doc == 'LaTeX' else r'` lifecycle'),
                 100*(1-cost('costar_si')/cost('static_large_10x'))),
                ('vs naive GRPO (%)', r'([.\d]+)' + suffix + (r'\$ over naive' if doc == 'LaTeX' else r'` savings vs\.'),
                 100*(1-cost('costar_si')/cost('naive_uniform_grpo')))])


def audit_paper_i(audit, data, docs):
    # Bounded, named result groups. Match printed values on the identified result
    # line rather than scanning the whole paper for coincidentally equal numbers.
    for document, text in docs.items():
        p = data['theorem_4_1']
        anchor = {'LaTeX': 'Exact match to iterated simplex normalization',
                  'README': '*The Perplexity Paradox in Verified Self-Iteration*',
                  'PAPER_FULL': 'Exact logistic growth of verified accuracy'}[document]
        audit.check_line(text, document + ' Perplexity Paradox', anchor, [
            ('final accuracy', r'0\.25\s*->\s*(0?\.\d+)' if document != 'LaTeX' else r'A_\{20\}=(0?\.\d+)', p['A_t_0_to_20_final']),
            ('verified PPL ratio', r'A_0 = ([.\d]+)' if document != 'LaTeX' else r'verified perplexity ratio \$([.\d]+)', p['ppl_ver_ratio_final']),
            ('generic PPL ratio', r'`([.\d]+)x` at' if document != 'LaTeX' else r'(?:generic cross-entropy ratio|generic perplexity ratio) \$([.\d]+)', p['ppl_gen_ratio_final'])])
        anchors = {'LaTeX': ('Across $4{,}000$ uniform', 'Hack mass amplified from', 'In Darwin-R4, mixing off-policy'),
                   'README': ('*Asynchronous Multi-Turn', '*Verifier Phase Transition', 'What is empirically measured on live weights'),
                   'PAPER_FULL': ('Calibrated to Halo 1.3.0*):', 'Early Stopping & Damped Geometric Anchor*):', 'Off-Policy Compression vs. Hinted')}
        groups = [
            ('theorem_4_4', anchors[document][0], [('delta_star_freedman_rare_spike_T1024', '0.00361'),
             ('delta_star_azuma_rare_spike_T1024', '18.50929'), ('optimal_breaker_m_star', '0.3974')]),
            ('theorem_4_6', anchors[document][1], [('B_star', '8.620842'), ('A_max', '0.965914'),
             ('kl_star_nats', '1.862439'), ('alpha_star_beta05', '0.768004')]),
            ('darwin_live_empirical', anchors[document][2], [('r4_offpolicy_code_kl_tok', '0.06170'),
             ('r4_1_onpolicy_code_kl_tok', '0.04459'), ('r4_2_onpolicy_agent_kl_tok', '0.02370'),
             ('cot_len_base_w0', '5487.5'), ('cot_len_r4_offpolicy', '4568.0'), ('cot_len_r4_1_onpolicy', '5110.5')])]
        for group, anchor, fields in groups:
            audit.check_line(text, document, anchor, [(field, fr'(?<![\d.])({re.escape(shown)})(?!\d)',
                                                      data[group][field]) for field, shown in fields])


def verifier_path(paper):
    return f'{PAPERS[paper]}/experiments/verify_and_run_all.py' if PAPERS[paper] else 'verify_theorems.py'


def run(args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, text=True, capture_output=True,
                          encoding='utf-8', timeout=120, env={**os.environ, 'PYTHONUTF8': '1'})


def probe_import(paper):
    # Exercise import with SymPy explicitly blocked, without running main() and
    # overwriting the canonical JSON/figures.
    probe = ('import runpy, sys; sys.modules["sympy"] = None; '
             'runpy.run_path(sys.argv[1], run_name="audit_import")')
    return run(['-c', probe, verifier_path(paper)])


def bib_fields(text):
    # BibTeX fields in these files are one per line, with nested case/accents.
    for match in re.finditer(r'^@\w+\{([^,]+),\s*\n(.*?)^\}', text, re.M | re.S):
        key, body = match.groups()
        fields = dict(re.findall(r'^\s*(\w+)\s*=\s*\{(.*)\},?\s*$', body, re.M))
        yield key, fields, re.search(r'arXiv:(\d{4}\.\d{4,5})', body)


def norm(text):
    decoded = unicodedata.normalize('NFKD', text.casefold())
    return ''.join(c for c in decoded if c.isalnum())


def bib_author(value):
    if ', ' in value:
        last, first = value.split(', ', 1)
        value = first + ' ' + last
    return norm(value)


def audit_bib(xml_path):
    atom = '{http://www.w3.org/2005/Atom}'
    feed = ET.parse(xml_path).getroot()
    by_id = {m[1]: entry for entry in feed.findall(atom + 'entry')
             if (m := re.search(r'/abs/(\d{4}\.\d{4,5})', entry.findtext(atom + 'id', '')))}
    for paper, folder in PAPERS.items():
        for key, fields, tag in bib_fields(read(f'{folder}/paper/references.bib' if folder else 'references.bib')):
            if tag is None:
                continue
            arxiv_id = tag[1]
            entry = by_id.get(arxiv_id)
            if entry is None:
                yield (paper, key, arxiv_id, 'NOT RETURNED', '')
                continue
            title = ' '.join(entry.findtext(atom + 'title', '').split())
            authors = [node.findtext(atom + 'name', '') for node in entry.findall(atom + 'author')]
            year = entry.findtext(atom + 'published', '')[:4]
            bib_authors = fields['author'].split(' and ')
            bib_names = [bib_author(name) for name in bib_authors if name != 'others']
            primary_names = list(map(norm, authors))
            valid_authors = bib_names == primary_names[:len(bib_names)] if bib_authors[-1] == 'others' else bib_names == primary_names
            diff = [f for f, ok in [('title', norm(fields['title']) == norm(title)),
                                     ('authors', valid_authors), ('year', fields['year'] == year)] if not ok]
            yield paper, key, arxiv_id, ', '.join(diff) or 'matches', f'{title} | {", ".join(authors)} | {year}'


def record(paper, target, check, verdict, name, value, reference, summary):
    return dict(agent_track='code_citations', paper=paper, target=target, check_type=check,
                verdict=verdict, metric_name=name, metric_value=float(value), baseline_or_bound=float(reference),
                script_path=SCRIPT, summary=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arxiv-xml', type=Path, help='Optional arXiv API Atom response')
    parser.add_argument('--suites', action='store_true', help='Also run all unittest and check_latex suites')
    parser.add_argument('--publish', action='store_true', help='Write checked rows to shared Qualia table once')
    args = parser.parse_args()
    records = []
    for paper, folder in PAPERS.items():
        audit = audit_numeric(paper)
        print(f'Paper {paper}: {audit.checked} numbers checked; {len(audit.mismatches)} mismatches', flush=True)
        for mismatch in audit.mismatches:
            print(f'  {mismatch}')
        records.append(record(paper, 'Published numbers', 'numeric', 'FLAW_CONFIRMED' if audit.mismatches else 'PASS_UNDER_STRESS',
                              'mismatches', len(audit.mismatches), 0, f'{audit.checked} fields checked. ' + '; '.join(audit.mismatches)))
        probe = probe_import(paper)
        print(f'Paper {paper} without SymPy: import exit={probe.returncode}', flush=True)
        if probe.returncode:
            print(probe.stderr.splitlines()[-1])
        records.append(record(paper, 'Verification entrypoint without SymPy', 'offline_import',
                              'LIMITATION_QUANTIFIED' if probe.returncode else 'PASS_UNDER_STRESS',
                              'import_failure', int(probe.returncode != 0), 0,
                              probe.stderr.splitlines()[-1] if probe.returncode else 'Fresh import; main not executed.'))
        if args.suites:
            tests = f'{folder}/tests' if folder else 'tests'
            latex = f'{folder}/paper/check_latex.py' if folder else 'check_latex.py'
            for name, command in [('unittest', ['-m', 'unittest', 'discover', '-s', tests]), ('check_latex', [latex])]:
                result = run(command)
                print(f'Paper {paper} {name}: exit={result.returncode}\n{result.stdout}{result.stderr}', flush=True)
                records.append(record(paper, name, 'regression_suite', 'FLAW_CONFIRMED' if result.returncode else 'PASS_UNDER_STRESS',
                                      'exit_code', result.returncode, 0,
                                      (re.search(r'Ran \d+ tests?', result.stderr) or [name])[0]))
    if args.arxiv_xml:
        citations = list(audit_bib(args.arxiv_xml))
        for row in citations:
            print('\t'.join(row))
        for paper in PAPERS:
            rows = [row for row in citations if row[0] == paper]
            flagged = [row for row in rows if row[3] != 'matches']
            records.append(record(paper, 'arXiv bibliography metadata', 'bibliography', 'LIMITATION_QUANTIFIED' if flagged else 'PASS_UNDER_STRESS',
                                  'records_requiring_manual_review', len(flagged), 0,
                                  f'{len(rows)} arXiv records screened. ' + '; '.join(f'{r[1]}: {r[3]}' for r in flagged)))
    sys.path.insert(0, str(ROOT))
    from toolkit.adaptive_ttc_scheduler import expected_compute_closed_form
    for k, a, b in [(1000, 1.00000000011, 100), (10, 0.7, 1e16)]:
        from decimal import localcontext
        with localcontext() as ctx:
            ctx.prec = 50
            shape_a, shape_b = Decimal(str(a)), Decimal(str(b))
            u, oracle = Decimal(1), Decimal(0)
            for j in range(k):
                oracle += u
                u *= (shape_b + j) / (shape_a + shape_b + j)
        actual = expected_compute_closed_form(k, a, b)
        print(f'Short-cap TTC K={k}: observed={actual:.15g}; oracle={float(oracle):.15g}')
        assert 1 <= actual <= k and abs(actual - float(oracle)) < 1e-10
        records.append(record('I', f'Stable expected compute K={k}', 'numeric_regression', 'BUG_FIXED',
                              'expected_rollouts', actual, float(oracle), 'Independent 50-digit Decimal recurrence.'))
    import math
    import numpy as np
    from toolkit.fixed_anchor_kl import compute_token_kl_np

    actual_kl = compute_token_kl_np(np.array([0., -50.]), np.array([-50., 0.]))
    exact_kl = 50 * math.tanh(25.)
    assert math.isclose(actual_kl, exact_kl, rel_tol=1e-13)
    print(f'Unsampled KL: observed={actual_kl:.15g}; oracle={exact_kl:.15g}')
    records.append(record('I', 'Exact unsampled KL', 'numeric_regression', 'BUG_FIXED',
                          'kl_nats', actual_kl, exact_kl, 'Binary analytic KL; sampled clipping is unchanged.'))

    from sleep_self_improvement.src.lambertw_theory import exact_jeffreys_next_error

    no_draw_error = exact_jeffreys_next_error(0.0, 1000, 10, 0, 1e-12, 1e-13)
    assert math.isclose(no_draw_error, 0.5, rel_tol=1e-14)
    print(f'Zero-rollout Jeffreys prior: observed={no_draw_error:.15g}; oracle=0.5')
    records.append(record('II', 'Rare-acceptance Jeffreys expectation', 'numeric_regression', 'BUG_FIXED',
                          'expected_error', no_draw_error, 0.5, 'Zero draws must return the Jeffreys prior mean.'))

    ppl_tex = read('main.tex')
    semantic_gaps = sum(bool(re.search(pattern, ppl_tex)) for pattern in (
        r'generic cross-entropy ratio \$[\d.]+\$', r'generic cross-entropy diverges \$[\d.]+\\times\$'))
    print(f'Paper I generic perplexity exponentiated ratios mislabeled cross-entropy: {semantic_gaps}')
    if semantic_gaps:
        records.append(record('I', 'Generic perplexity versus cross-entropy', 'units', 'FLAW_CONFIRMED',
                              'mislabeled_ratios', semantic_gaps, 0, 'Saved ppl_gen_ratio_final is exp(delta H), not a cross-entropy ratio.'))
    if args.publish:
        import qualia
        row_ids = [f'{TASK}:{r["paper"]}:{r["check_type"]}:{r["target"]}' for r in records]
        print(asyncio.run(qualia.table('paper-audit-results').write(records, row_ids=row_ids)))


if __name__ == '__main__':
    main()
