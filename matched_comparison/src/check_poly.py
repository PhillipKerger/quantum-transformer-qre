"""Compare tail subtraction with direct multiprecision Chebyshev partial sums."""
import mpmath as mp,numpy as np
from poly import trunc
from common import write
mp.mp.dps=155
results=[]
for s,d in [(2.,8),(10.,22),(49.,76),(94.,131),(151.,205)]:
    coeff=[mp.exp(-s)*mp.besseli(k,s)*(2 if k else 1) for k in range(d+1)]
    x=np.array([-1.,-.82,-.125,0.,.04,.65,1.])
    v=trunc(x,s,d)
    y=np.array([float(mp.fsum(c*mp.chebyt(k,mp.mpf(float(xi))) for k,c in enumerate(coeff))) for xi in x])
    rel=np.max(np.abs(y-v))/np.linalg.norm(y)
    tail=2*mp.exp(-s)*mp.besseli(d+1,s)
    # Extreme negative scores may have a tiny exact state component.
    ratio=max(abs(float(vv)-float(yy))/(abs(float(yy))+float(tail)) for vv,yy in zip(v,y))
    assert rel<1e-12 and ratio<1.e-9,(s,d,rel,ratio)
    results.append(dict(s=s,d=d,n=len(x),rel=rel,component_scaled_error=ratio))
write('multiprecision.csv',results)
print(results)
