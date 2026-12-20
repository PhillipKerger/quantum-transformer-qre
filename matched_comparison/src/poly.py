"""Stable numerical Chebyshev replay by subtracting the omitted tail.
Skellam masses from a Poisson autocorrelation. No QSP phase simulation.
"""
import numpy as np, math
from functools import lru_cache
@lru_cache(maxsize=1000)
def logfac(n):
    return np.array([math.lgamma(i+1.) for i in range(n)])
def trunc(x,s,d):
    if not 0<s<500 or np.abs(x).max()>1+1e-9:raise ValueError('out of tested numerical range')
    x=np.clip(x,-1,1)
    n=int(max(d+64,s+20*math.sqrt(s+1)+80))
    p=np.exp(-s/2+np.arange(n)*math.log(s/2)-logfac(n))
    # k>d, positive coefficients 2 exp(-s) I_k(s).
    wt=2*np.correlate(p,p,'full')[n+d:]
    keep=np.flatnonzero(wt>=max(wt[0]*1.e-17,1.e-300))
    exact=np.exp(s*(x-1))
    if not len(keep):return exact
    m=keep[-1]+1
    terms=wt[:m,None]*np.cos(np.arange(d+1,d+1+m)[:,None]*np.arccos(x)[None,:])
    out=exact-terms.sum(axis=0)
    assert np.all(np.isfinite(out))
    return out
