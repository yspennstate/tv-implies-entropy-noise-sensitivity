#!/usr/bin/env python3
"""Independent adversarial audit of this paper; imports no this paper implementation.

Enumerated laws, not sampled trajectories. Expected failures attack stronger
statements outside the theorem. Numerical checks are evidence, not a proof.
Run: python3 referee_check.py --output referee_checks.json
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path
import random

import mpmath as mp
import numpy as np

SEED = 20261201483
random.seed(SEED)
rng = np.random.default_rng(SEED)
counts = Counter()
cases = Counter()
worst = defaultdict(float)
records = {}


def le(name, lhs, rhs, tol=3e-11):
    if isinstance(lhs, mp.mpf) or isinstance(rhs, mp.mpf):
        assert mp.isfinite(lhs) and mp.isfinite(rhs), (name, lhs, rhs)
    else:
        assert math.isfinite(float(lhs)) and math.isfinite(float(rhs)), (name, lhs, rhs)
    gap = (lhs-rhs)/max(1.,abs(lhs),abs(rhs))
    counts[name] += 1
    worst[name] = max(worst[name],float(gap))
    assert gap <= tol, (name, lhs, rhs)


def close(name, lhs, rhs, tol=3e-11):
    le(name, abs(lhs - rhs), 0., tol)


def ent(p):
    return math.fsum(-float(x) * math.log(float(x)) for x in p if x > 0)


def exponent(m, rho):
    return .5 if rho == 1 else -.5 * math.expm1(m / 2 * math.log1p(-rho))


def stats(P, p=None):
    P = np.asarray(P, dtype=float)
    if p is None:
        p = np.sum(P, axis=1)
    p = np.asarray(p, dtype=float)
    close('mass', P.sum(), 1.)
    close('marginal_rows', np.max(np.abs(P.sum(axis=1) - p)), 0.)
    close('marginal_columns', np.max(np.abs(P.sum(axis=0) - p)), 0.)
    keep = p > 0
    P = P[np.ix_(keep, keep)]
    p = p[keep]
    Q = np.outer(p, p)
    d = math.fsum(np.abs(P-Q).ravel()) / 2
    I = math.fsum(float(x)*math.log(float(x/y)) for x,y in zip(P.ravel(),Q.ravel()) if x>0)
    H = ent(p)
    R = np.maximum(P-Q, 0.)
    J = -np.log(p)
    residual = math.fsum(float(R[i,j])*math.log(float(P[i,j]/Q[i,j]))
                         for i,j in zip(*np.where(R > 0)))
    layer = float(np.sum(R*np.minimum.outer(J,J)))
    le('MI_nonnegative', -I, 0.)
    le('MI_le_entropy', I, H)
    le('Pinsker_correct_direction', 2*d*d, I)
    le('residual_KL', I, d+residual)
    le('minimum_information', residual, layer)
    le('entropy_delta_lower', ent([d/2, 1-d/2]), H)
    close('maximal_coupling_overlap',float(np.minimum(P,Q).sum()),1-d)
    if len(p) > 1:
        error = min(1.,max(0.,1-float(np.trace(P))))
        le('Fano_identity_estimator',H-I,ent([error,1-error])+error*math.log(len(p)-1))
        le('finite_entropy_continuity',abs(ent(P.ravel())-2*H),
           ent([d,1-d])+d*math.log(P.size-1))
    if np.any(R > 0):
        le('pointwise_minimum', float(np.max(np.log(P[R>0]/Q[R>0])-
                                           np.minimum.outer(J,J)[R>0])), 0.)
    return P, p, H, I, d, R, J, layer


def abstract(P, p, b):
    P,p,H,I,d,R,J,layer = stats(P,p)
    # Integrate step functions exactly in their breakpoints, using float logs.
    levels = sorted(set([0.] + list(J)))
    exact_layer = 0.
    upper_layer = 0.
    for lo,hi in zip(levels,levels[1:]):
        chosen = J > (lo+hi)/2
        u = float(p[chosen].sum())
        mass = float(R[np.ix_(chosen,chosen)].sum())
        exact_layer += (hi-lo)*mass
        upper_layer += (hi-lo)*min(d,u**b)
    close('layer_cake_identity', layer, exact_layer)
    le('layer_smallset', layer, upper_layer)
    le('layer_interpolation', upper_layer, H*d**(1-1/b))
    le('abstract_information_bound', I, d+H*d**(1-1/b))
    return H,I,d


def product_law(mu, n, rho):
    """Sum over the independently refreshed coordinate subsets explicitly."""
    words = list(itertools.product(range(len(mu)), repeat=n))
    nu = [math.prod(mu[a] for a in w) for w in words]
    P = []
    for u,weight in zip(words,nu):
        row = []
        for v in words:
            conditional = 0
            for mask in itertools.product([0,1], repeat=n):
                term = 1
                for a,b,refresh in zip(u,v,mask):
                    term *= rho*mu[b] if refresh else (1-rho)*int(a==b)
                conditional += term
            row.append(weight*conditional)
        P.append(row)
    return words,nu,P


def push(P, nu, labels):
    labels = list(labels)
    alphabet = sorted(set(labels))
    at = {v:i for i,v in enumerate(alphabet)}
    K = len(alphabet)
    result = [[0 for _ in range(K)] for _ in range(K)]
    p = [0 for _ in range(K)]
    for i,a in enumerate(labels):
        p[at[a]] += nu[i]
        for j,b in enumerate(labels):
            result[at[a]][at[b]] += P[i][j]
    return np.array(result,dtype=float),np.array(p,dtype=float)


def set_partitions(N):
    # Independent recursive placement of each point into existing/new blocks.
    def visit(blocks, i):
        if i == N:
            labels = [0]*N
            for label,block in enumerate(blocks):
                for v in block:
                    labels[v] = label
            yield labels
            return
        for j in range(len(blocks)):
            blocks[j].append(i)
            yield from visit(blocks,i+1)
            blocks[j].pop()
        blocks.append([i])
        yield from visit(blocks,i+1)
        blocks.pop()
    yield from visit([],0)


def exhaustive_maps():
    laws = [([Fraction(1,2)]*2, Fraction(1,2)),
            ([Fraction(1,3),Fraction(2,3)],Fraction(1,7))]
    for mu,rho in laws:
        _,nu,P = product_law(mu,3,rho)
        assert sum(nu) == 1 and sum(map(sum,P)) == 1
        nmap = 0
        b = 1/(1-exponent(float(min(mu)),float(rho)))
        for labels in set_partitions(8):
            B,p = push(P,nu,labels)
            abstract(B,p,b)
            nmap += 1
        assert nmap == 4140
        cases['exhaustive_partition_maps'] += nmap


def subset_tests():
    for mu in [[Fraction(1,2)]*2,[Fraction(1,17),Fraction(16,17)]]:
        for rho in map(Fraction,['0.001','0.1','0.5','0.99','1']):
            _,nu,P = product_law(mu,3,rho)
            b = 1/(1-exponent(float(min(mu)),float(rho)))
            for mask in range(256):
                A = [i for i in range(8) if mask & (1 << i)]
                u = sum(nu[i] for i in A)
                joint = sum(P[i][j] for i in A for j in A)
                le('every_input_smallset',float(joint),float(u)**b)


def stationary_asymmetric():
    maximum_asymmetry = 0.
    for _ in range(600):
        k = int(rng.integers(2,8))
        flow = np.diag(rng.lognormal(0,4,size=k))
        for _ in range(2*k):
            cycle = rng.choice(k,size=int(rng.integers(2,k+1)),replace=False)
            weight = float(np.exp(rng.uniform(-15,5)))
            for i,j in zip(cycle,np.roll(cycle,-1)):
                flow[i,j] += weight
        flow /= flow.sum()
        p = flow.sum(axis=1)
        t = float(rng.uniform(.0001,.9999))
        P = (1-t)*flow+t*np.outer(p,p)
        maximum_asymmetry = max(maximum_asymmetry,float(np.max(abs(P-P.T))))
        # Find the largest permissible b, testing ALL nontrivial output sets.
        admissible = math.inf
        for mask in range(1,2**k-1):
            A = [i for i in range(k) if mask & (1 << i)]
            u = float(p[A].sum())
            joint = float(P[np.ix_(A,A)].sum())
            if joint > 0:
                admissible = min(admissible,math.log(joint)/math.log(u))
        assert admissible > 1-1e-10
        b = 1+(admissible-1)*.9
        if b > 1:
            abstract(P,p,b)
        cases['asymmetric_stationary_couplings'] += 1
    records['maximum_coupling_asymmetry'] = maximum_asymmetry


def direct_operators():
    for _ in range(160):
        mu = rng.dirichlet([.3,.3,.3])
        words,nu,P = product_law(mu,2,.5)
        nu = np.array(nu)
        # Generator built by changing one coordinate, including self-loops.
        L = np.zeros((9,9))
        at = {w:i for i,w in enumerate(words)}
        for i,w in enumerate(words):
            for coord in range(2):
                for a,prob in enumerate(mu):
                    v = list(w); v[coord] = a
                    L[i,at[tuple(v)]] += prob
                L[i,i] -= 1
        C = 4/min(mu)
        g = rng.normal(size=9)
        norm2 = float(nu @ (g*g))
        entropy = float(np.sum(nu*g*g*np.log(g*g/norm2)))
        le('tensor_LSI', entropy, C*float(-nu @ (g*(L@g))))
        t = float(rng.uniform(.01,2))
        _,_,raw = product_law(mu,2,1-math.exp(-t))
        T = np.array(raw)/nu[:,None]
        _,_,raw2 = product_law(mu,2,1-math.exp(-2*t))
        T2 = np.array(raw2)/nu[:,None]
        close('semigroup_square',np.max(abs(T@T-T2)),0.)
        close('self_adjoint',np.max(abs(nu[:,None]*T-(nu[:,None]*T).T)),0.)
        f = np.exp(rng.uniform(-10,10,size=9))
        p = 1+math.exp(-4*t/C)
        le('direct_hypercontractivity',math.sqrt(float(nu @ ((T@f)**2))),
           float(nu @ f**p)**(1/p))
        A = rng.integers(0,2,size=9)
        close('half_time_identity',float(nu @ (A*(T2@A))),float(nu @ ((T@A)**2)))
        # Independently differentiate the changing logarithmic norm.
        s = t/2
        def normlog(v):
            _,_,rawv = product_law(mu,2,1-math.exp(-v))
            h = np.array(rawv)@f/nu
            q = 1+(p-1)*math.exp(4*v/C)
            return math.log(float(nu @ h**q))/q
        eps = 1e-5
        derivative = (normlog(s+eps)-normlog(s-eps))/(2*eps)
        le('hypercontractive_norm_derivative',derivative,0.,tol=1e-7)


def high_precision():
    with mp.workdps(280):
        for tiny in ['.5','1e-6','1e-30','1e-80']:
            for rho in map(mp.mpf,['1e-30','.01','.5','.999999999999']):
                mu = [mp.mpf(tiny),1-mp.mpf(tiny)]
                for n in [1,2,3]:
                    words,nu,P = product_law(mu,n,rho)
                    for labels in [[int(all(w)) for w in words],list(range(len(words))),
                                   [sum(w) for w in words]]:
                        k = max(labels)+1
                        B = [[mp.mpf(0) for _ in range(k)] for _ in range(k)]
                        p = [mp.mpf(0)]*k
                        for i,a in enumerate(labels):
                            p[a] += nu[i]
                            for j,b in enumerate(labels):
                                B[a][b] += P[i][j]
                        H = -sum(v*mp.log(v) for v in p if v)
                        d = sum(abs(B[i][j]-p[i]*p[j]) for i in range(k) for j in range(k))/2
                        # Nonnegative KL summands avoid cancellation of MI.
                        I = mp.mpf(0)
                        for i,j in itertools.product(range(k),repeat=2):
                            Q = p[i]*p[j]
                            if Q:
                                z = B[i][j]/Q
                                I += Q*((z*mp.log(z) if z else 0)-z+1)
                        alpha = -mp.expm1(min(mu)/2*mp.log1p(-rho))/2
                        assert alpha > 0
                        le('high_precision_main',I,d+H*d**alpha,tol=1e-200)
        for z in [mp.mpf(0),mp.mpf(1)]+[mp.power(10,k) for k in range(-120,121)]:
            phi = (z*mp.log(z) if z else 0)-z+1
            rhs = (z-1)*mp.log(z) if z >= 1 else 1-z
            le('pointwise_KL',phi,rhs,tol=1e-200)
        for _ in range(2000):
            a,b = [mp.exp(float(v)) for v in rng.uniform(-50,50,2)]
            q = 1+mp.exp(float(rng.uniform(-15,5)))
            le('scalar_energy',(a**(q/2)-b**(q/2))**2,
               q*q/(4*(q-1))*(a-b)*(a**(q-1)-b**(q-1)),tol=1e-200)


def compressed_resampling(e, logM, rho):
    a = 1-e
    invM = mp.exp(-logM)
    s = e*invM
    r = 1-rho
    P00 = r*a+rho*a*a
    I = (P00*mp.log(r/a+rho)+2*rho*a*e*mp.log(rho)
         +e*(r+rho*s)*(mp.log(r+rho*s)-mp.log(e)+logM)
         +rho*e*e*(1-invM)*mp.log(rho))
    H = -a*mp.log(a)-e*mp.log(e)+e*logM
    d = r*(2*e-e*e*(1+invM))
    return H,I,d


def counterexample_attempts():
    diagonal = []
    changing_law = []
    countable_law = []
    with mp.workdps(250):
        for k in [4,8,16,32,64,1024,65536]:
            e = mp.mpf(1)/k
            logM = k*k*mp.log(2)
            H = -(1-e)*mp.log(1-e)-e*mp.log(e)+e*logM
            d = 2*e-e*e*(1+mp.exp(-logM))
            a = (1-mp.power(mp.mpf('.5'),mp.mpf('.25')))/2
            diagonal.append({'k':k,'delta':mp.nstr(d,15),'H':mp.nstr(H,15),
                             'I_over_H':'1','purported_bound_violated':bool(H>d+H*d**a)})
            H,I,d = compressed_resampling(e,logM,mp.mpf('.5'))
            m = e*mp.exp(-logM)
            alpha = -mp.expm1(m/2*mp.log(mp.mpf('.5')))/2
            le('varying_law_actual_bound',I,d+H*d**alpha,tol=1e-200)
            changing_law.append({'k':k,'delta':mp.nstr(d,15),
                                 'I_over_H':mp.nstr(I/H,15),
                                 'uniform_binary_exponent_fails':bool(I>d+H*d**a)})
        # Fixed countable law: block k has mass 2^-k^2/k^2, size 2^(2^(k^2)).
        # A finite output map keeps only block k; apply it to n=k^3 coordinates.
        # TV of product pairs is bounded by n times one-coordinate TV.
        for k in range(2,9):
            e = mp.power(2,-k*k)/(k*k)
            logM = mp.power(2,k*k)*mp.log(2)
            H,I,d = compressed_resampling(e,logM,mp.mpf('.5'))
            countable_law.append({'k':k,'coordinates':k**3,
                                  'TV_upper_bound':mp.nstr(k**3*d,15),
                                  'output_entropy':mp.nstr(k**3*H,15),
                                  'I_over_H':mp.nstr(I/H,15)})
        # AND, using entropy identity rather than KL summation.
        rows = []
        for n in [4,16,64,256,1024]:
            with mp.workdps(3*n+80):
                e = mp.power(2,-n); joint11 = mp.power(mp.mpf(3)/8,n)
                marginal = [1-e,e]
                joint = [1-2*e+joint11,e-joint11,e-joint11,joint11]
                H = -sum(v*mp.log(v) for v in marginal)
                I = 2*H+sum(v*mp.log(v) for v in joint)
                d = 2*(joint11-e*e)
                b = mp.log(mp.mpf(8)/3)/mp.log(2)
                le('AND_lower',joint11*mp.log(joint11/(e*e))-joint11+e*e,I,tol=1e-200)
                le('AND_upper',I,joint11*mp.log(joint11/(e*e))+2*joint11,tol=1e-200)
                alpha = -mp.expm1(mp.log(mp.mpf('.5'))/4)/2
                le('AND_main',I,d+H*d**alpha,tol=1e-200)
                rows.append({'n':n,'I_over_H':mp.nstr(I/H,15),
                             'ratio_to_leading_term':mp.nstr(I/H/((2-b)*joint11/e),15),
                             'linear_coefficient_required':mp.nstr(I/H/d,15)})
    assert diagonal[-1]['purported_bound_violated']
    assert changing_law[-1]['uniform_binary_exponent_fails']
    records.update(rare_diagonal=diagonal,varying_finite_law=changing_law,
                   fixed_countable_law_maps=countable_law,AND=rows)


def walk_tests():
    cases = [('Z',{-1:Fraction(1,4),0:Fraction(1,4),1:Fraction(1,2)},0,lambda a,b:a+b),
             ('D_infinity',{(0,0):Fraction(1,5),(0,1):Fraction(3,10),(1,1):Fraction(1,2)},
              (0,0),lambda a,b:(a[0]+(-1)**a[1]*b[0],(a[1]+b[1])%2))]
    for name,mu,identity,mul in cases:
        Hmu = ent(mu.values())
        for rho in map(Fraction,['0','0.1','0.5','1']):
            pair = {(a,b):(1-rho)*pa*int(a==b)+rho*pa*pb
                    for a,pa in mu.items() for b,pb in mu.items()}
            law = {(identity,identity):Fraction(1)}
            for n in range(1,9):
                nxt = defaultdict(Fraction)
                for (a,b),v in law.items():
                    for (c,d),w in pair.items():
                        nxt[mul(a,c),mul(b,d)] += v*w
                law = nxt
                states = sorted(set(a for a,b in law)|set(b for a,b in law))
                at = {v:i for i,v in enumerate(states)}
                B = np.zeros((len(states),len(states)))
                for (a,b),v in law.items():
                    B[at[a],at[b]] = float(v)
                P,p,H,I,d,*_ = stats(B)
                le('walk_entropy_lower',Hmu,H)
                if rho:
                    alpha = exponent(float(min(mu.values())),float(rho))
                    le('walk_main',I,d+H*d**alpha)
                    le('walk_ratio',I/H,d**alpha+d/Hmu)
                else:
                    close('rho_zero',I,H)
                if rho == 1:
                    close('rho_one',d,0.)


def random_maps():
    best = {'I_over_claimed_bound':-1.}
    for _ in range(250):
        k = int(rng.integers(2,4)); n = int(rng.integers(1,4))
        mu = rng.dirichlet(np.full(k,.2))
        rho = float(rng.uniform(.0001,.9999))
        words,nu,raw = product_law(mu,n,rho)
        labels = rng.integers(0,8,size=len(words))
        B,p = push(raw,nu,labels)
        alpha = exponent(float(min(mu)),rho)
        H,I,d = abstract(B,p,1/(1-alpha))
        le('random_map_main_original_exponent',I,d+H*d**alpha)
        # TV/KL data processing relative to the actual input product pair.
        _,_,_,Iin,din,*_ = stats(raw,nu)
        le('TV_data_processing',d,din)
        le('KL_data_processing',I,Iin)
        # Do not rank ratios formed entirely from floating point roundoff
        # (e.g. a constant map with H=0, I approximately 2e-16).
        value = I/(d+H*d**alpha) if H>1e-10 and d>1e-12 else 0.
        if value > best['I_over_claimed_bound']:
            best = {'I_over_claimed_bound':value,'mu':list(mu),'n':n,'rho':rho,'delta':d,'I':I,'H':H}
    records['worst_random_map'] = best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',default='referee_checks.json')
    args = parser.parse_args()
    for test in [exhaustive_maps,subset_tests,stationary_asymmetric,direct_operators,
                 high_precision,counterexample_attempts,walk_tests,random_maps]:
        test()
        print(test.__name__+': PASS',flush=True)
    report = {'status':'PASS','seed':SEED,'independent_of_author_code':True,
              'arithmetic':'Fraction for exhaustive cube/walk laws; float64 logs; mpmath 280+ digits for extreme cases',
              'counts':dict(counts),'case_counts':dict(cases),'total_checks':sum(counts.values()),
              'maximum_positive_scaled_gaps':dict(worst),'adversarial_records':records,
              'scope':'Finite tests do not prove the theorem. Expected failures concern stronger statements only.'}
    Path(args.output).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':report['status'],'total_checks':report['total_checks'],'counts':dict(counts)},indent=2))


if __name__ == '__main__':
    main()
