"""Exact finite mathematical checks, not model observations. Run with Python 3.10+; --capture optional."""
import argparse
import asyncio
import json
from fractions import Fraction as F
from itertools import product
from math import log
from pathlib import Path


def dot(x,y):
    return sum(a*b for a,b in zip(x,y,strict=True))


def fill(cap, mass, reverse=True):
    # Indices ordered by increasing acceptance probability; all capacities positive here.
    u = [F(0)]*len(cap)
    for i in sorted(range(len(u)),reverse=reverse):
        u[i] = min(F(1), mass/cap[i])
        mass -= u[i]*cap[i]
    assert mass == 0
    return tuple(u)


def vertices(cap, mass):
    # All but at most one coordinate are 0/1 at a vertex of this slice of the cube.
    out = set()
    for k,ck in enumerate(cap):
        for bits in product((0,1),repeat=len(cap)-1):
            v = list(bits)
            v.insert(k,0)
            v[k] = (mass-dot(cap,v))/ck
            if 0 <= v[k] <= 1:
                out.add(tuple(v))
    return out


def kl_lift(z, budget):
    if budget >= -log(z):
        return 1-z
    lo,hi=z,1.
    for _ in range(62):
        q=(lo+hi)/2
        if q == 1: break
        if q*log(q/z)+(1-q)*log((1-q)/(1-z)) <= budget: lo=q
        else: hi=q
    return lo-z


def exhaust():
    z = (F(1,4),F(1,2),F(3,4))
    mu = (F(1,3),)*3
    pos = tuple(x*y for x,y in zip(mu,z))
    neg = tuple(x-y for x,y in zip(mu,pos))
    grid = [F(i,12) for i in range(7)]
    counts = []
    for k in (1,2,3,4,8):
        d = tuple((1-x)-(1-x)**k for x in z)
        h = tuple(x*y for x,y in zip(mu,d))
        cases, strict = 0,0
        for b,c in product(grid,repeat=2):
            m=b+c
            U=dot(pos,fill(mu,m))
            va,vc=vertices(pos,b),vertices(neg,c)
            values=[dot(h,a)-dot(h,r) for a,r in product(va,vc)]
            low=dot(h,fill(pos,b))-dot(h,fill(neg,c))
            high=dot(h,fill(pos,b,False))-dot(h,fill(neg,c,False))
            assert (min(values),max(values))==(low,high)
            # Dual upper bound: in a fixed world, optimize over the full box of monotone lifts.
            upper=min(sum(t*max(x-y,0) for t,x,y in zip(h,a,r)) for a,r in product(va,vc))
            assert max(0,low)==upper
            assert (low>0)==(k>1 and b>U)
            if k==2: assert low>=b-U
            cases+=1
            strict+=int(low>0)
        counts.append(dict(K=k,compatible_moment_pairs=cases,positive_minimax=strict,interval_and_dual_exact=True))
    # Numerical sanity check only; the KL monotonicity proof uses data processing.
    zs=[i/128 for i in range(1,128)]
    for eps in (0.0001,0.01,0.1,1.,4.):
        ds=[kl_lift(x,eps) for x in zs]
        for x,y,d,e in zip(zs,zs[1:],ds,ds[1:]):
            assert d/x+1e-11>=e/y and d/(1-x)<=e/(1-y)+1e-11
    return counts


def counterexample():
    # Two mathematical worlds, identical initial marginals and joint (verdict, truth) law.
    mu,z=(F(1,5),F(4,5)),(F(1,4),F(3,4))
    a=(F(0),F(1))
    worlds={'reversal':(F(1),F(0)),'least_favourable':(F(0),F(3,4))}
    rows=[]
    for name,r in worlds.items():
        b=sum(w*p*t for w,p,t in zip(mu,z,a))
        m=b+sum(w*(1-p)*t for w,p,t in zip(mu,z,r))
        U=dot(tuple(w*p for w,p in zip(mu,z)),fill(mu,m))
        assert (b,m,U)==(F(3,5),F(3,4),F(9,16))
        previous=None
        for k in (1,2,4,8):
            q=tuple(1-(1-p)**k for p in z)
            score=sum(w*(s*t+(1-s)*v) for w,s,t,v in zip(mu,q,a,r))
            guaranteed=(1-(F(1,4))**(k-1))/20
            assert score-m>=guaranteed
            if name=='least_favourable': assert score-m==guaranteed
            if name=='reversal' and k>=4: assert score<previous
            previous=score
            rows.append(dict(world=name,K=k,accuracy_exact=str(score),accuracy_pct=float(score*100),
                        accepted_pct=float(100*dot(mu,q)),min_gain_pp=float(100*guaranteed),
                        correct_accepted=str(b),baseline=str(m),between_ceiling=str(U)))
    return rows


async def capture(results):
    import qualia
    for key, rows in results.items():
        t=qualia.table('binary-verifier-minimax-'+key+'-v1',title='Vérification mathématique du minimax : '+key)
        receipt=await t.write(rows,row_ids=[f"{r.get('world','grid')}-{r['K']}" for r in rows])
        check=await t.read()
        assert len(check['rows'])==len(rows)
        print(receipt['table_id'],check['rows'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',action='store_true')
    args=parser.parse_args()
    results={'grid':exhaust(),'example':counterexample()}
    (Path(__file__).resolve().parents[1]/'audit/verifier_minimax_exact.json').write_text(json.dumps(results,indent=2)+'\n')
    if args.capture: asyncio.run(capture(results))
    else: print(results)
