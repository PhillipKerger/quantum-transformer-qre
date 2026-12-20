"""Explicit state-preparation comparator for positive square-root probabilities.
Simulate each emitted controlled-rotation block on its populated subspace.
"""
import numpy as np, math
from floors import levels
from reanalyze import write

def tree(z,b=26):
    levels(len(z))
    v=np.exp((z-z.max())/2)
    out=[]
    while len(v)>1:
        l,r=v[::2],v[1::2]
        half=np.arctan2(r,l)
        step=2*np.pi/(1<<b)
        out.append(np.rint(half/step)*step)
        v=np.sqrt(l*l+r*r)
    return out[::-1]

def gray_block(half):
    # 2*FWHT(half)/m in reflected Gray order. Last CX closes the cycle.
    m=len(half);x=half.copy();j=1
    while j<m:
        z=x.reshape(-1,2*j);u,v=z[:,:j].copy(),z[:,j:].copy()
        z[:,:j]=u+v;z[:,j:]=u-v;j*=2
    for t in range(m):
        g=t^(t>>1);yield 'ry',2*x[g]/m
        if m>1:
            k=(t+1)%m;toggle=g^k^(k>>1)
            assert toggle.bit_count()==1
            yield 'cx',toggle.bit_length()-1
def synthesize(scores):
    amp=np.ones(1);ry=cx=0
    for half in tree(scores):
        left=amp;right=np.zeros_like(amp);idx=np.arange(len(amp))
        for gate,x in gray_block(half):
            if gate=='ry':
                ry+=1;c=math.cos(x/2);s=math.sin(x/2)
                left,right=c*left-s*right,s*left+c*right
            else:
                cx+=1;mask=((idx>>x)&1)>0
                left[mask],right[mask]=right[mask],left[mask]
        amp=np.column_stack((left,right)).ravel()
    return amp,ry,cx

def exercise():
    rows=[];rng=np.random.default_rng(20261224)
    for n in (256,512,1024):
        for label,z in [('uniform',np.zeros(n)),('normal',rng.normal(size=n)),('sharp',rng.normal(size=n)*30),
                        ('skew',np.linspace(-400,0,n)),('paired',np.tile([-3.,-3.,3.,3.],n//4))]:
            amp,ry,cx=synthesize(z);ref=np.exp((z-z.max())/2);ref/=np.linalg.norm(ref)
            err=float(np.linalg.norm(amp-ref));bd=levels(n)*np.pi/2**26
            tv=float(np.abs(amp**2-ref**2).sum()/2)
            assert (ry,cx)==(n-1,n-2) and tv<=err+1e-12 and err<=bd+1e-12
            rows.append(dict(n=n,case=label,ry=ry,cx=cx,state_l2=err,tv=tv,l2_bound=bd))
    write('direct_simulation.csv',rows)
if __name__=='__main__':exercise()
