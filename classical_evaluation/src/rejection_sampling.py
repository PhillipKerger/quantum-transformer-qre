"""Random-access classical sampler for bounded-logit softmax (analytic ideal).
The caller supplies a valid bound; no pass over the context is needed to find it.
Floating-point implementation approximates the exact real-arithmetic algorithm.
"""
from __future__ import annotations
import math
import numpy as np


def sample_softmax_support(m, logit, b, draws, rng):
    """IID samples from softmax on m allowed keys; |logit(i)| <= b is a contract.
    Returns accepted key indices and proposal count. Invalid observed bounds raise.
    """
    if m < 1 or draws < 1 or not math.isfinite(b) or b < 0 or b > 350:
        raise ValueError('invalid support/draw count or numerically impractical envelope')
    accepted=np.empty(draws,dtype=np.int64);j=0;proposals=0
    while j<draws:
        k=int(rng.integers(m));x=float(logit(k));proposals+=1
        if not math.isfinite(x) or abs(x)>b+1e-12:
            raise ValueError('queried logit violates supplied envelope')
        if rng.random()<math.exp(min(0.,x-b)):
            accepted[j]=k;j+=1
    return accepted,proposals


def guo_sampled_row(sequence,query,wq,wk,wv,alpha0,b,draws,rng,causal=True):
    """Access only the query and proposed/accepted rows; no precomputed K or V.
    alpha0 and b must be certified by the caller / loader, not inferred by scan.
    The input sequence is indexable by row. No full array coercion or norm scan.
    """
    if not 0<=query<len(sequence) or not alpha0>0:
        raise ValueError('invalid query or alpha0')
    s_query=np.asarray(sequence[query],dtype=float)
    t=wk@(s_query@wq)/alpha0
    m=query+1 if causal else len(sequence)
    idx,proposals=sample_softmax_support(m,lambda i: np.dot(sequence[i],t),b,draws,rng)
    # Average embeddings first, then project once. Re-reading accepted rows is explicit.
    accum=np.zeros_like(s_query)
    for i in idx:accum+=sequence[int(i)]
    return (accum/draws)@wv, {'proposals':proposals,'accepted':draws,'row_reads':1+proposals+draws}


def draws_for_markov(Bv,eps,delta):
    """Sufficient sample size for P(||estimate-y||_2>eps)<=delta."""
    if Bv<0 or eps<=0 or not 0<delta<1:raise ValueError('invalid accuracy parameters')
    return max(1,math.ceil(Bv*Bv/(eps*eps*delta)))
