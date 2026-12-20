"""Log-domain cost of preparing ONE square-root softmax row. No hardware extrapolation."""
import numpy as np
from math import log
LN10=log(10.)
LN2=log(2.)

def degree(s, log_tol, basis):
    """Sufficient truncation degree for g(x)=exp(s(x-1)) on [-1,1].
    Poisson (Taylor) or two-sided Skellam (Chebyshev) Chernoff bounds.
    """
    s,log_tol=np.broadcast_arrays(np.asarray(s,float),np.asarray(log_tol,float))
    if (s<0).any() or (log_tol>=0).any() or not np.isfinite(s+log_tol).all():
        raise ValueError('positive tolerance below one and nonnegative finite scale required')
    if basis not in ('Taylor','Chebyshev'):raise ValueError('basis')
    # Small s can make the first discarded term negligible.
    safe=np.maximum(s,1e-100)
    def ok(k):
        if basis=='Taylor':
            loss=k*np.log(k/safe)-k+safe
            return (k>=safe)&(loss>=-log_tol)
        loss=k*np.arcsinh(k/safe)-k*k/(np.hypot(k,safe)+safe)
        return loss>=LN2-log_tol
    hi=np.ceil(4*(1+s-log_tol)).astype(np.int64)
    if np.any(~ok(hi)):raise ArithmeticError('degree bracket')
    lo=np.zeros_like(hi)
    while (hi-lo>1).any():
        mid=np.maximum(1,(lo+hi)//2)
        yes=ok(mid)
        hi=np.where(yes,mid,hi)
        lo=np.where(yes,lo,mid)
    return np.where(s==0,0,hi-1)

def log_aa(log_a, eps, method):
    """Log of odd preparation length including inverses. eps/4 is the failure amplitude target."""
    log_a=np.asarray(log_a,float)
    if (log_a>1e-10).any() or not np.isfinite(log_a).all():raise ValueError('invalid amplitude')
    if not 0<eps<1:raise ValueError('eps')
    a=np.exp(np.clip(log_a,-34.,0.))
    if method=='fixed':
        const=np.arccosh(4/eps)
        with np.errstate(divide='ignore'):
            ratio=const/np.arctanh(a)
    elif method=='known':
        const=np.pi/2
        ratio=const/np.arcsin(a)
    else:raise ValueError('method')
    odd=np.maximum(1,2*np.ceil((ratio-1)/2)+1)
    # For a < exp(-34), report the asymptotic log to avoid materializing enormous counts.
    return np.where(log_a < -34,np.log(const)-log_a,np.log(odd))

def estimate(n, b, logZ, eps=1e-3, route='LCU', direct=False, a0=None, radius=None):
    """b bounds the shifted scores for a specified access model, logZ uses the SAME shift.
    All epsilon guarantees are conditional on declared input/synthesis budgets.
    """
    if n<2 or n&(n-1) or not 0<eps<1:raise ValueError('power-of-two n and eps in (0,1)')
    if route not in ('LCU','QSVT') or (direct and route!='QSVT'):raise ValueError('invalid route')
    b,logZ=np.broadcast_arrays(np.asarray(b,float),np.asarray(logZ,float))
    if not np.isfinite(b+logZ).all() or np.any(b<0) or np.any(np.abs(logZ-log(n))>b+1e-6):
        raise ValueError('check score shift and envelope')
    if radius is not None:
        if route!='LCU':raise ValueError('local Taylor domain only')
        radius=np.broadcast_to(np.asarray(radius,float),b.shape)
        if np.any(radius<0) or np.any(radius>b+1e-7) or np.any(np.abs(logZ-log(n))>radius+1e-6):
            raise ValueError('invalid entry bound')
    s=b/2
    log_rms=(logZ-log(n)-b)/2
    log_tol=log_rms+log(eps/8)
    bits=int(np.log2(n))
    if a0 is None:a0=4*(max(bits,10)+2) # illustrative standalone score oracle
    if route=='LCU':
        # Pad unused Taylor tail mass with a zero block. Full row constant gets weight sqrt(n).
        if radius is None:
            logCscaled=np.log1p((np.sqrt(n)-1)*np.exp(-s))
            d=np.maximum(1,degree(s,log_tol,'Taylor'))
        else:
            # The signal remains X=z/b, but the approximation only needs to hold for |z|<=radius.
            # Keep the actual finite monomial coefficient sum in this case.
            log_rms=(logZ-log(n)-radius)/2
            log_tol=log_rms+log(eps/8)
            d=np.maximum(1,degree(radius/2,log_tol,'Taylor'))
            u=np.full_like(s,.5*log(n))
            term=np.zeros_like(s)
            log_s=np.log(np.maximum(s,1e-200))
            for k in range(1,int(np.max(d))+1):
                term=term+log_s-log(k)
                u=np.where(d>=k,np.logaddexp(u,term),u)
            logCscaled=u-radius/2
        logA=.5*log(n)+log_rms-logCscaled
        # Explicit binary SELECT implementation with disjoint power registers.
        m=np.floor(np.log2(np.maximum(d,1))).astype(np.int64)+1
        K=np.where(d>0,(1<<m)-1,0)
        # Illustration of block workspace. No AA flags, input internals or data trees.
        workspace=np.where(d>0,K*a0+np.maximum(0,K-1)*bits+2*(m+1)+2,0)
        per=K
        logC=logCscaled+(s if radius is None else radius/2)
    else:
        # Diagonal eigenvalue transform of g/2. Chebyshev truncation has sup norm <=1/2.
        logA=log_rms-LN2
        d=np.maximum(1,degree(s,log_tol,'Chebyshev'))
        # Arbitrary-parity QSVT uses d signal calls + one controlled call.
        per=(d+1)*(1 if direct else 2)
        workspace=np.full_like(d,(a0 if direct else 2*a0+bits+2)+2)
        logC=LN2+s+.5*log(n)
    if np.any(logA>1e-6):raise ValueError('invalid success amplitude or matrix contract')
    logA=np.minimum(logA,0.)
    # Known-amplitude scenario for ideal reference, and fixed-point with a conservative lower bound.
    lknown=log_aa(logA,eps,'known')
    lfixed=log_aa(logA+np.log1p(-eps/4),eps,'fixed')
    logper=np.log(np.maximum(per,1))
    if np.any(d==0):raise ValueError('constant-degree shortcut must be accounted separately')
    out=dict(scale=b,logZ=logZ,degree=d,log10_C=logC/LN10,log10_success=2*logA/LN10,
             log10_tol=log_tol/LN10,poly_abs_bits=np.ceil(-log_tol/LN2),
             calls_per_prepare=per,block_workspace=workspace,log10_L_known=lknown/LN10,
             log10_L_fixed=lfixed/LN10,log10_calls_known=(lknown+logper)/LN10,
             log10_calls_fixed=(lfixed+logper)/LN10)
    return out

def scenarios(frame):
    """Return score scale, shifted logZ and flag for direct diagonal access."""
    col=lambda key:frame[key].to_numpy(float)
    mode=frame.condition.iloc[0]
    z=col('logZ')
    if mode in ('FF','SS'):
        yield 'paper_'+mode,np.ones_like(z),z,False
        return
    for k in ('F','S','QK'):
        yield 'matrix_'+k,col('t')*col('beta_'+k),z,False
    yield 'row_l2',col('l2'),z,False
    yield 'centered_row_l2',col('centered_l2'),z-col('mean'),False
    yield 'overlap_raw',col('overlap_raw'),z,True
    yield 'overlap_centered',col('overlap_centered'),z-col('mean'),True
    yield 'range_diag',col('half_range'),z-(col('min')+col('max'))/2,True

def smooth_qsvt(n,b,logZ,radius,eps=1e-3):
    """Constructive degree and fixed-point budget for a bounded C1 extension with Jackson smoothing.
    Input is the same matrix block as in S16. A certified upper bound R on every row entry is extra.
    Degree and call counts remain in log space. Phase synthesis is not charged.
    """
    b,z,r=np.broadcast_arrays(np.asarray(b,float),np.asarray(logZ,float),np.asarray(radius,float))
    if np.any((b<=0)|(r<0)|(r>b+1e-6)|(z>log(n)+r+1e-6)) or not 0<eps<1:
        raise ValueError('bad domain')
    log_rms=(z-log(n)-r)/2
    log_tol=log_rms+log(eps/8)
    M=(b/2)**2+b/2
    log_m=(np.log(3*np.pi**2*M/8)-log_tol)/2
    m=np.maximum(2,np.ceil(np.exp(np.minimum(log_m,34))))
    ld=np.where(log_m>34,log_m+LN2,np.log(2*m-2))
    lp=np.where(log_m>34,log_m+2*LN2,np.log(2*(2*m-1)))
    la=log_rms-log(4)
    lfixed=log_aa(la+np.log1p(-eps/4),eps,'fixed')
    lknown=log_aa(la,eps,'known')
    return dict(scale=b,entry_upper=r,log10_degree=ld/LN10,log10_C=(.5*(log(n)+r)+log(4))/LN10,
                log10_success=2*la/LN10,log10_L_fixed=lfixed/LN10,log10_calls_fixed=(lp+lfixed)/LN10,
                log10_calls_known=(lp+lknown)/LN10,poly_abs_bits=np.ceil(-log_tol/LN2))
