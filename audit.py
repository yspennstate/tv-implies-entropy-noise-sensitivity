#!/usr/bin/env python3
"""Second implementation: high precision and direct norm/operator checks.
This is an independent code path, not an external-person audit.
"""
import itertools, json, math
from pathlib import Path
import mpmath as mp
import numpy as np
mp.mp.dps=120
rng=np.random.default_rng(1100483)
counts={};gaps={}
def ck(name,lhs,rhs,tol=2e-11):
    counts[name]=counts.get(name,0)+1
    assert mp.isfinite(lhs) and mp.isfinite(rhs), (name, 'nonfinite value')
    gap=float(lhs-rhs);gaps[name]=max(gaps.get(name,0),gap)
    assert gap<=tol*max(1,abs(float(lhs)),abs(float(rhs))),(name,lhs,rhs)

def mv(a, v):
    return np.sum(a*v[None,:],axis=1)

def inner(a,b):
    return np.sum(a*b)

def kronall(mats):
    out=np.array([[1.]])
    for a in mats:out=np.kron(out,a)
    return out

# Build actual product transition matrices, rather than using endpoint
# small-set estimates as assumptions.
for rep in range(300):
    k=int(rng.integers(2,5));n=int(rng.integers(1,4))
    mu=rng.dirichlet(np.ones(k));m=float(min(mu));C=4/m
    t=float(rng.uniform(.001,3)); p=1+math.exp(-4*t/C)
    one=math.exp(-t)*np.eye(k)+(1-math.exp(-t))*np.ones((k,1))*mu[None,:]
    T=kronall([one]*n); law=mu.copy()
    for i in range(n-1):law=np.kron(law,mu)
    f=np.exp(rng.uniform(-5,5,size=k**n))
    h=mv(T,f)
    ck('direct_hypercontractivity',math.sqrt(inner(law,h**2)),(inner(law,f**p))**(1/p))
    g=np.log(f);g/=math.sqrt(inner(law,g**2))
    # Tensor entropy versus actual -<g,Lg>.
    L=np.zeros_like(T)
    for i in range(n):
        E=kronall([np.ones((k,1))*mu[None,:] if j==i else np.eye(k) for j in range(n)])
        L+=E-np.eye(len(law))
    ent=float(inner(law,g*g*np.log(np.maximum(g*g,1e-300))))
    ck('direct_product_LSI',ent,C*float(-inner(law,g*mv(L,g))))
    A=rng.integers(0,2,size=len(law));u=float(inner(law,A))
    ck('direct_semigroup_smallset',float(inner(law,A*mv(T,mv(T,A)))),u**(2/p))

# High-precision random output maps with highly biased input laws.
for tiny in ['0.000001','0.001','0.1','0.5']:
    mu=[mp.mpf(tiny),1-mp.mpf(tiny)]
    for rho in [mp.mpf('.001'),mp.mpf('.5'),mp.mpf('.999')]:
        for n in [1,2,3,4]:
            words=list(itertools.product(range(2),repeat=n));N=len(words)
            for mode in ['identity','sum','and']:
                labels=list(range(N)) if mode=='identity' else [sum(w) if mode=='sum' else int(all(w)) for w in words]
                K=max(labels)+1;P=mp.matrix(K,K)
                for i,a in enumerate(words):
                    for j,b in enumerate(words):
                        v=mp.mpf(1)
                        for x,y in zip(a,b):v*=mu[x]*((1-rho)*int(x==y)+rho*mu[y])
                        P[labels[i],labels[j]]+=v
                marginal=[sum(P[i,j] for j in range(K)) for i in range(K)]
                H=-sum(v*mp.log(v) for v in marginal if v)
                I=sum(P[i,j]*mp.log(P[i,j]/(marginal[i]*marginal[j])) for i in range(K) for j in range(K) if P[i,j])
                delta=sum(abs(P[i,j]-marginal[i]*marginal[j]) for i in range(K) for j in range(K))/2
                alpha=(1-(1-rho)**(min(mu)/2))/2
                ck('high_precision_main',I,delta+H*delta**alpha,tol=1e-100)

# An actual resampling family rules out a universal linear bound I/H <= C delta.
# AND_n has eps=2^-n and q=P(AND(U)=AND(V)=1)=(3/8)^n for rho=1/2.
# Use enough precision to distinguish every matrix entry from independence.
rare=[]
for n in [4,8,16,32,64,128,256,512]:
    with mp.workdps(max(120,2*n)):
        eps=mp.mpf(2)**(-n);q=(mp.mpf(3)/8)**n
        P=[[1-2*eps+q,eps-q],[eps-q,q]];p=[1-eps,eps]
        H=-sum(v*mp.log(v) for v in p)
        I=sum(P[i][j]*mp.log(P[i][j]/(p[i]*p[j])) for i in range(2) for j in range(2))
        delta=sum(abs(P[i][j]-p[i]*p[j]) for i in range(2) for j in range(2))/2
        ck('AND_delta_formula',abs(delta-2*(q-eps**2)),0,tol=1e-100)
        a=(1-mp.mpf('.5')**mp.mpf('.25'))/2
        ck('AND_main',I,delta+H*delta**a,tol=1e-100)
        ell=mp.log(q/eps**2)
        ck('AND_information_lower',q*ell-q+eps**2,I,tol=1e-100)
        ck('AND_information_upper',I,q*ell+2*q,tol=1e-100)
        b=mp.log(mp.mpf(8)/3,2)
        leading=(2-b)*q/eps
        rare.append(dict(n=n,delta=mp.nstr(delta,15),I_over_H=mp.nstr(I/H,15),
                         ratio_to_asymptotic=mp.nstr(I/H/leading,15),
                         I_over_H_delta=mp.nstr(I/H/delta,15)))

# The pointwise KL residual inequalities, including endpoints and scales.
for z in [mp.mpf(0),mp.mpf(1)]+[mp.mpf(10)**k for k in range(-100,101)]:
    F=(z*mp.log(z) if z else 0)-z+1
    if z>=1:ck('pointwise_KL_positive',F,(z-1)*mp.log(z),tol=1e-100)
    else:ck('pointwise_KL_negative',F,1-z,tol=1e-100)

report=dict(status='PASS',precision='120 decimal digits, increased to 2n for AND_n',
            direct_operator_cases=300,checks=counts,maximum_positive_gaps=gaps,AND_family=rare,
            independence='Separate implementation by the same authoring process; no external reviewer.')
Path('audit_checks.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(status=report['status'],checks=counts,maximum_positive_gaps=gaps),indent=2))
