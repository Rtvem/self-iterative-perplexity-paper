"""Finite-group identities and conditional costs. No fitting, generation or sampling.
From the repository root: python benchmarks/star_deadline_theory.py [--capture]
Requires sympy; --capture also requires a Qualia runtime.
"""
import argparse
import asyncio
import json
from collections import defaultdict
from fractions import Fraction as F
from math import comb
from pathlib import Path

import sympy as sp

ROOT = Path(__file__).resolve().parents[1] / 'audit'
K = 8
D = 768


def w(n):
    return 2 - F(n, K) if n else F(0)


def count_lattice():
    # Sufficient statistics: i short successes, j long successes, K-i-j failures.
    return [(i, n-i) for n in range(K+1) for i in range(n+1)]


def check_fields():
    s, l, r = sp.symbols('s l r')  # r = short length / long length
    states = count_lattice()
    def basis(i, j):
        return comb(K, i)*comb(K-i, j)*s**i*l**j*(1-s-l)**(K-i-j)
    def field(a, b):
        return (sum(basis(i,j)*a[i,j]/s for i,j in states if i),
                sum(basis(i,j)*b[i,j]/l for i,j in states if j))
    def phi(z):
        return sum((1-(1-z)**m)/m for m in range(1,K+1))
    # Compare the multinomial score field with the analytical potential by polynomial identity.
    for bonus in [0, 1]:
        a = {(i,j): (w(i+j)*i/(i+j) if i else F(0)) + bonus*int(i>0) for i,j in states}
        b = {(i,j): w(i+j)*j/(i+j) if j else F(0) for i,j in states}
        potential = 2*phi(s+l)-(s+l)+bonus*phi(s)
        for x, component in zip((s,l), field(a,b), strict=True):
            assert sp.expand(component-sp.diff(potential,x)) == 0
        # Reconstruct the only potential coefficients allowed by total mass.
        f = {(0,0): F(0)}
        for i,j in states[1:]:
            left, down = f.get((i-1,j),0), f.get((i,j-1),0)
            f[i,j] = (w(i+j)+bonus*int(i>0)+i*left+j*down)/(i+j)
            assert (i*(f[i,j]-left), j*(f[i,j]-down)) == (a[i,j], b[i,j])
    a = {(i,j): w(i+j) if i else F(0) for i,j in states}
    b = {(i,j): 0 if i else w(j)*r for i,j in states}
    u,v = field(a,b)
    curl = sp.expand(sp.diff(u,l)-sp.diff(v,s))
    assert curl.subs(r,1) != 0
    # Both elementary squares would have to close for a single r.
    roots = [sp.solve(a[1,j]-a[1,j-1]-(b[1,j]-b[0,j])/j, r)[0] for j in (1,2)]
    assert roots[0] != roots[1] and sp.expand(curl.subs(r,roots[0])) != 0
    # An independent check on the largest common proposal floor across admissible counts.
    threshold = max(1+F(j,i+j)/(w(i+j)+1) for i,j in states if i)
    assert threshold == 1+F(K-1,2*K)
    print('Exact checks:', len(states), 'count states; incompatible ratios:', *roots, 'common floor:', threshold)
    return [dict(j=j, K=K, required_ratio=str(x), lattice_size=len(states),
                 uniform_gradient_identity=True, bonus_gradient_identity=True,
                 min_universal_bound=float(threshold)) for j,x in enumerate(roots,1)]


def load_regraded(parquets):
    """Accepted lengths under the repaired final-answer rule."""
    from regrade_rollouts import answers, value

    gold = answers(parquets)
    groups = defaultdict(list)
    for wave in ['rtx', 'r2-rtx', 'r3-rtx']:
        with (ROOT / f'qwen4-star-harvest-{wave}/rollouts.jsonl').open() as stream:
            for row in map(json.loads, stream):
                if value(row['text']) == gold[row['problem_id']]:
                    groups[row['problem_id']].append(row['completion_tokens'])
    return [sorted(lengths) for lengths in groups.values()]


def load_successes():
    groups = defaultdict(list)
    for wave in ['rtx', 'r2-rtx', 'r3-rtx']:
        path = ROOT / f'qwen4-star-harvest-{wave}/rollouts.jsonl'
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                assert type(row['passed']) is bool and row['completion_tokens'] > 0
                groups[row['problem_id']].append(row)
    assert len(groups) == 900
    solved = {}
    for pid, group in groups.items():
        assert sorted(x['rollout_idx'] for x in group) == list(range(K))
        lengths = sorted(x['completion_tokens'] for x in group if x['passed'])
        if lengths:
            solved[pid] = lengths
    with (ROOT/'qwen4-star-r3-combined/sft_794.jsonl').open() as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    assert len(records) == len(solved) == len({x['problem_id'] for x in records})
    for x in records:
        lengths = solved[x['problem_id']]
        assert x['completion_tokens'] == lengths[0] and x['n_correct'] == len(lengths)
        assert w(len(lengths)) == F(x['difficulty_weight'])
    return list(solved.values())


def targets(cost):
    n, i = len(cost), sum(t <= D for t in cost)
    base = [F(1,n)]*n
    bonus = [(w(n)/n + (F(1,i) if t <= D else 0))/(w(n)+int(i>0)) for t in cost]
    assert sum(base) == sum(bonus) == 1
    return base, bonus


def conditional_frontier(groups):
    # One archived completion per solved problem; expectations are exact over the common draw.
    N = len(groups)
    minimum = F(sum(c[0] for c in groups),N)
    mixed = sum(c[0] <= D < c[-1] for c in groups)
    long_only = sum(c[0] > D for c in groups)
    pairs = [(c, *targets(c)) for c in groups]
    gap = sum(sum(max(a,b)*(t-c[0]) for t,a,b in zip(c,p0,p1,strict=True)) for c,p0,p1 in pairs)/N
    empirical_floor = max(sum(map(max,p0,p1)) for _,p0,p1 in pairs)
    universal = 1+F(K-1,2*K)
    r10 = max(universal, 10*gap/minimum)
    output = []
    for label, bound in [('smallest_universal',universal),('two',F(2)),('four',F(4)),('ten_pct_cost',r10)]:
        expected, m2_base, m2_bonus = F(0), F(0), F(0)
        for c,p0,p1 in pairs:
            q = [max(a,b)/bound for a,b in zip(p0,p1,strict=True)]
            assert sum(q) <= 1
            q[0] += 1-sum(q)
            assert sum(q)==1 and min(q)>0
            expected += sum(t*prob for t,prob in zip(c,q,strict=True))
            for p in (p0,p1):
                weights = [a/b for a,b in zip(p,q,strict=True)]
                assert max(weights) <= bound and all(qi*wi==pi for qi,wi,pi in zip(q,weights,p,strict=True))
            m2_base += sum(a*a/z for a,z in zip(p0,q,strict=True))
            m2_bonus += sum(a*a/z for a,z in zip(p1,q,strict=True))
        assert expected/N == minimum + gap/bound
        output.append(dict(design=label, solved=N, short_only=N-mixed-long_only, mixed=mixed, long_only=long_only,
                           deadline=D, ratio_cap=float(bound), observed_floor=float(empirical_floor),
                           mean_shortest=float(minimum), mean_extra_coefficient=float(gap),
                           mean_archived_cost=float(expected/N), extra_pct=float(100*gap/(bound*minimum)),
                           mean_m2_base=float(m2_base/N), mean_m2_bonus=float(m2_bonus/N)))
    return output


def cap_bounds():
    rows = []
    for directory, model, cap, size in [('qwen4-star-eval200-rtx','star_sft_r3b',768,200),
                                         ('qwen4-star-ood-math500','star_sft_r3b_math500',1024,300)]:
        with (ROOT/directory/'problem_results.jsonl').open() as stream:
            obs = [r for r in map(json.loads,stream) if r['measurement']==model]
        assert len(obs) == len({r['problem_id'] for r in obs}) == size
        assert all(type(r['passed']) is bool and 0 < r['completion_tokens'] <= cap for r in obs)
        at_cap = [r for r in obs if r['completion_tokens']==cap]
        right = sum(r['passed'] for r in at_cap)
        wrong = len(at_cap)-right
        rows.append(dict(model=model, n=size, cap=cap, solved=sum(r['passed'] for r in obs),
                         near_failed=sum(not r['passed'] and r['completion_tokens']>=cap-4 for r in obs),
                         exact_failed=wrong, exact_passed=right, lower_pp=-100*right/size, upper_pp=100*wrong/size))
    return rows


async def record(tables):
    import qualia
    for key, (title, column, rows) in tables.items():
        table = qualia.table('star-theory-'+key+'-v1', title=title)
        receipt = await table.write(rows, row_ids=[str(r[column]) for r in rows])
        snapshot = await table.read()
        assert len(snapshot['rows']) == len(rows)
        print(key, receipt.get('table_id'), snapshot['rows'][0])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', action='store_true')
    args = parser.parse_args()
    tables = {'curl': ('STaR: exact polynomial identities and incompatible length ratios','j',check_fields()),
              'coupling': ('STaR: common one-trace proposal, conditional archived token cost','design',conditional_frontier(load_successes())),
              'cap': ('R3B: bounds for extending a prefix-stable decoding cap','model',cap_bounds())}
    summary = {k:rows for k,(_,_,rows) in tables.items()}
    print(json.dumps(summary,indent=2))
    (ROOT/'star_deadline_theory.json').write_text(json.dumps(summary,indent=2)+'\n')
    if args.capture:
        asyncio.run(record(tables))
