#!/usr/bin/env python3
"""Reproducible checks for this paper. No sampling of random-walk trajectories.
Exact rational laws are used for small walks and Boolean partitions; logarithms
and the remaining inequality checks use float64. Seeded stress tests are labeled.
"""
from __future__ import annotations
import argparse, itertools, json, math
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
import numpy as np

SEED = 483110
TOL = 3e-10
COUNTS = defaultdict(int)
WORST = defaultdict(float)

def check(name, lhs, rhs, tol=TOL):
    COUNTS[name] += 1
    assert math.isfinite(float(lhs)) and math.isfinite(float(rhs)), (name, "nonfinite value")
    gap = float(lhs-rhs)
    WORST[name] = max(WORST[name], gap)
    if gap > tol * max(1., abs(float(lhs)), abs(float(rhs))):
        raise AssertionError((name, lhs, rhs, gap))

def entropy(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-np.dot(p, np.log(p)))

def alpha(mu_min, rho):
    if rho == 1: return .5
    return -.5 * math.expm1((mu_min/2) * math.log1p(-rho))

def measure(P):
    P=np.asarray(P,dtype=float)
    p=P.sum(axis=1); py=P.sum(axis=0)
    check('equal_marginal', np.max(np.abs(p-py)), 0)
    Q=p[:,None]*p[None,:]
    delta=float(np.abs(P-Q).sum()/2)
    H=entropy(p)
    nz=P>0
    I=float(np.sum(P[nz]*np.log(P[nz]/Q[nz])))
    S=np.maximum(P-Q,0)
    J=np.zeros_like(p); J[p>0]=-np.log(p[p>0])
    K=np.minimum(J[:,None],J[None,:])
    layer=float(np.sum(S*K))
    check('residual_KL', I, delta+layer)
    check('MI_nonnegative', -I, 0)
    check('MI_entropy', I, H)
    if delta>0:
        check('entropy_delta_lower', entropy([delta/2,1-delta/2]), H)
    return p,H,I,delta,layer

def test_pair(P, mu_min, rho):
    p,H,I,d,layer=measure(P)
    a=alpha(mu_min,rho); b=1/(1-a)
    check('main_bound', I, d+H*d**a)
    # Independent exact step integration of the proposed layer-cake bound.
    J=-np.log(p[p>0]); weights=p[p>0]
    levels=sorted(set([0.]+list(J)))
    integ=0.
    for lo,hi in zip(levels,levels[1:]):
        t=(lo+hi)/2
        mass=float(weights[J>t].sum())
        integ+=(hi-lo)*min(d,mass**b)
    check('layer_integral', layer, integ)
    check('integral_power', integ, H*d**a)
    return dict(H=H,I=I,delta=d,alpha=a,bound=d+H*d**a,ratio=(1-I/H if H>0 else None))

def pair_law(mu,rho):
    return {(x,y):(1-rho)*v*(x==y)+rho*v*w
            for x,v in mu.items() for y,w in mu.items()}

def walks():
    # Dihedral multiplication (z,e)(w,d)=(z+(-1)^e w,e+d mod 2).
    cases=[('Z_symmetric',{(-1,):F(1,2),(1,):F(1,2)},lambda x,y:(x[0]+y[0],),(0,)),
           ('Z_biased',{(-1,):F(1,4),(0,):F(1,4),(1,):F(1,2)},lambda x,y:(x[0]+y[0],),(0,)),
           ('D_infinity_lazy',{(0,0):F(1,3),(0,1):F(1,3),(1,1):F(1,3)},lambda x,y:(x[0]+(-1)**x[1]*y[0],(x[1]+y[1])%2),(0,0)),
           ('C2_periodic',{(1,):F(1)},lambda x,y:((x[0]+y[0])%2,),(0,))]
    rows=[]
    for name,mu,mul,e in cases:
        for rho in [F(0),F(1,10),F(1,2),F(9,10),F(1)]:
            inc=pair_law(mu,rho); joint={(e,e):F(1)}
            for n in range(1,13):
                new=defaultdict(F)
                for (x,y),v in joint.items():
                    for (s,t),w in inc.items():
                        if w: new[(mul(x,s),mul(y,t))]+=v*w
                joint=dict(new)
                assert sum(joint.values())==1
                states=sorted(set(x for x,y in joint)|set(y for x,y in joint))
                ix={x:i for i,x in enumerate(states)}
                mat=np.zeros((len(states),len(states)))
                for (x,y),v in joint.items():mat[ix[x],ix[y]]=float(v)
                if rho>0:
                    stats=test_pair(mat,float(min(mu.values())),float(rho))
                else:
                    _,H,I,d,_=measure(mat); check('rho_zero_diagonal',abs(H-I),0)
                    stats=dict(H=H,I=I,delta=d)
                if rho==1:check('rho_one_independence',stats['delta'],0)
                if n in [1,4,12]:rows.append(dict(model=name,n=n,rho=str(rho),**stats))
    return rows

def partitions(n):
    # Restricted growth strings enumerate all set partitions exactly once.
    def rec(a,maximum):
        if len(a)==n:
            yield a;return
        for k in range(maximum+2):yield from rec(a+[k],max(maximum,k))
    yield from rec([0],0)

def boolean_partitions():
    # All Bell(8)=4140 maps up to output relabeling on the 3-cube, rho=1/2.
    n=3; words=list(itertools.product([0,1],repeat=n)); N=len(words)
    raw=[[F(1,8)*np.prod([F(3,4) if a==b else F(1,4) for a,b in zip(u,v)])
          for v in words] for u in words]
    count=0
    for lab in partitions(N):
        k=max(lab)+1; P=[[F(0) for _ in range(k)] for _ in range(k)]
        for i in range(N):
            for j in range(N):P[lab[i]][lab[j]]+=raw[i][j]
        test_pair(P,.5,.5)
        count+=1
    assert count==4140
    return count

def smallsets():
    # Exhaust all 2^8 events; check standard sharp Boolean b=2/(2-rho)
    # as well as the conservative finite-law exponent actually proved here.
    words=np.array(list(itertools.product([0,1],repeat=3)))
    for rho in [.01,.1,.5,.9,1.]:
        D=np.sum(words[:,None,:]!=words[None,:,:],axis=2)
        P=(.5**3)*(.5*rho)**D*(1-.5*rho)**(3-D)
        for mask in range(256):
            v=np.array([(mask>>i)&1 for i in range(8)])
            u=float(v.mean()); z=float(v@P@v)
            check('Boolean_smallset_sharp',z,u**(2/(2-rho)))
            check('Boolean_smallset_conservative',z,u**(1/(1-alpha(.5,rho))))

def seeded_stress(rng):
    # Arbitrary couplings audit the residual lemma separately from noise.
    for _ in range(2000):
        k=int(rng.integers(2,20)); A=rng.gamma(.2,1,size=(k,k)); P=A+A.T;P/=P.sum()
        measure(P)
    # Biased alphabets and arbitrary maps of products; laws are fully enumerated.
    for _ in range(500):
        k=int(rng.integers(2,5)); n=int(rng.integers(1,4)); mu=rng.dirichlet(np.ones(k)*.3)
        rho=float(rng.uniform(.001,.999))
        words=list(itertools.product(range(k),repeat=n)); N=len(words)
        P=np.ones((N,N))
        for d in range(n):
            aa=np.array([w[d] for w in words]); single=(1-rho)*np.diag(mu)+rho*np.outer(mu,mu)
            P*=single[aa[:,None],aa[None,:]]
        lab=rng.integers(0,min(N,12),size=N); R=np.zeros((max(lab)+1,max(lab)+1))
        np.add.at(R,(lab[:,None],lab[None,:]),P)
        test_pair(R,float(min(mu)),rho)
    # One-site LSI and scalar energy inequality, including signed g.
    for _ in range(10000):
        k=int(rng.integers(2,12)); mu=rng.dirichlet(np.ones(k)*.5)
        g=rng.normal(size=k); g/=math.sqrt(float(mu@g**2))
        ent=float(mu@(g*g*np.log(np.maximum(g*g,1e-300))))
        var=float(mu@g**2-(mu@g)**2)
        check('one_site_LSI',ent,4/min(mu)*var)
        a,b=np.exp(rng.uniform(-12,12,size=2)); q=float(rng.uniform(1.001,5))
        check('scalar_energy',(a**(q/2)-b**(q/2))**2,q*q/(4*(q-1))*(a-b)*(a**(q-1)-b**(q-1)))
    # Min(delta,u^b) <= delta^(1-1/b)*u on many scales.
    for _ in range(10000):
        d,u=np.exp(rng.uniform(-600,0,size=2)); b=float(rng.uniform(1.0001,2))
        check('min_interpolation',min(d,u**b),d**(1-1/b)*u,tol=1e-12)

def rare_diagonal():
    # Analytic compressed family p0=1-eps, pi=eps/M; diagonal coupling.
    # M can be huge: use log M, no invented finite arrays.
    rows=[]
    for k in [4,8,16,32,64,128]:
        eps=1/k; logM=k*k*math.log(2)
        H=entropy([eps,1-eps])+eps*logM
        d=2*eps-eps*eps*(1+math.exp(-logM))
        # For a rare event the diagonal coupling has joint probability eps.
        a=alpha(.5,.5); rhs=eps**(1/(1-a))
        assert eps>rhs
        rows.append(dict(k=k,eps=eps,log_M=logM,M_power_of_two=k*k,H=H,I_over_H=1.,delta=d,
                         violates_product_smallset=True))
    # Verify compressed delta formula on actual finite matrices.
    for eps in [.001,.1,.4,.9]:
        for M in [1,2,5,20]:
            p=np.array([1-eps]+[eps/M]*M)
            _,H,I,d,_=measure(np.diag(p))
            check('diagonal_delta',abs(d-(1-float(p@p))),0)
            check('diagonal_MI',abs(I-H),0)
    return rows

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='checks.json');args=parser.parse_args()
    rng=np.random.default_rng(SEED)
    rows=walks(); smallsets(); count=boolean_partitions(); seeded_stress(rng); rare=rare_diagonal()
    report=dict(seed=SEED,tolerance=TOL,arithmetic='Fraction for walk laws and exhaustive partitions; float64 for logs and stress tests',
                partitions=count,checks=dict(COUNTS),maximum_positive_gaps=dict(WORST),walks=rows,rare_diagonal=rare,status='PASS')
    Path(args.output).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(status=report['status'],partitions=count,checks=dict(COUNTS),maximum_positive_gaps=dict(WORST)),indent=2))
if __name__=='__main__':main()
