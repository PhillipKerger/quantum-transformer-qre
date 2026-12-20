"""Small-polynomial numerical checks. Phase angles and full circuits are outside this experiment."""
import numpy as np
from numpy.polynomial.chebyshev import chebval,chebvander
from scipy.optimize import linprog
from scipy.special import ive,gammaln
from pathlib import Path
import pandas as pd
from scale_cost import degree,estimate
OUT=Path(__file__).resolve().parents[1]/'results'
def cheb(s,d):
    c=ive(np.arange(d+1),s)
    c[1:]*=2.
    return c
def taylor(s,d):
    k=np.arange(d+1)
    return np.exp(-s+k*np.log(s)-gammaln(k+1))
def grid_fit(s,d):
    pts=np.cos(np.linspace(0,np.pi,max(513,32*(d+1)+1)))
    g=np.exp(s*(pts-1))
    v=chebvander(pts,d)
    mat=np.vstack([v,-v])
    res=linprog(np.r_[np.zeros(d+1),1.],A_ub=np.column_stack([mat,-np.ones(len(mat))]),
       b_ub=np.r_[g,-g],bounds=[(None,None)]*(d+1)+[(0,None)],method='highs',
       options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
    if not res.success:raise ArithmeticError(res.message)
    return res.x[:-1],res.fun
def minimax(s,tol,dmax):
    lo=-1;hi=dmax
    while hi-lo>1:
        d=(hi+lo)//2
        _,err=grid_fit(s,d)
        if err<=tol:hi=d
        else:lo=d
    while True:
        c,err=grid_fit(s,hi)
        # Bound the between-grid gap using Bernstein's inequality on the finite trigonometric polynomial.
        tail=1e-15
        D=max(hi,int(degree(s,np.log(tail),'Chebyshev')))
        diff=cheb(s,D)
        diff[:len(c)]-=c
        count=512*D
        x=np.cos(np.linspace(0,np.pi,count+1))
        ub=np.max(np.abs(chebval(x,diff)))/(1-np.pi*D/(2*count))+tail+1e-12
        if ub<=tol:break
        hi+=1
        if hi>dmax+2:raise ArithmeticError('LP refinement failed')
    # The /2 is applied outside, as in the QSVT cost model. Shrinking ensures boundedness.
    return hi,err,ub,np.max(np.abs(chebval(x,c)/(1+ub)-np.exp(s*(x-1))))
def polynomial_table():
    samples=[]
    for b in [1.,4.,16.,64.,256.]:
        s=b/2
        x=np.cos(np.linspace(0,np.pi,8193))
        exact=np.exp(s*(x-1))
        for tol in (1e-3,1e-6):
            dt=int(degree(s,np.log(tol),'Taylor'));dc=int(degree(s,np.log(tol),'Chebyshev'))
            pt=np.polynomial.polynomial.polyval(x,taylor(s,dt))
            pc=chebval(x,cheb(s,dc))
            et=max(abs(pt-exact));ec=max(abs(pc-exact))
            assert max(et,ec)<tol
            dm,em,um,after=minimax(s,tol,dc)
            assert after<=2*tol
            samples.append(dict(b=b,scalar_tol=tol,Taylor_degree=dt,Chebyshev_degree=dc,
                Taylor_grid_error=et,Chebyshev_grid_error=ec,LP_degree=dm,LP_grid_error=em,
                LP_envelope=um,LP_rescaled_grid_error=after))
    pd.DataFrame(samples).to_csv(OUT/'polynomial_checks.csv',index=False)
def replay():
    results=[]
    for m in ['distil','gpt2']:
        data=np.load(OUT/f'useful_scores_{m}.npz')
        z=data['z'].reshape(-1,256)
        mx=z.max(axis=1);mn=z.min(axis=1)
        b=(mx-mn)/2
        x=(z-(mx+mn)[:,None]/2)/b[:,None]
        lz=np.logaddexp.reduce(z,axis=1)
        ref=np.exp((z-lz[:,None])/2)
        for eps in [1e-3,1e-6]:
            metrics=estimate(256,b,lz-(mx+mn)/2,eps,'QSVT',True)
            test=np.empty_like(ref)
            for i in range(len(b)):
                test[i]=chebval(x[i],cheb(b[i]/2,int(metrics['degree'][i])))/2
            p=np.mean(test**2,axis=1)
            ideal=1/(4*256*np.exp(mx-lz))
            assert np.max(np.abs(np.log10(ideal)-metrics['log10_success']))<1e-10
            normalized=test/np.linalg.norm(test,axis=1)[:,None]
            err=np.linalg.norm(ref-normalized,axis=1)
            tv=.5*np.sum(abs(ref**2-normalized**2),axis=1)
            assert max(err)<eps/4 and max(tv)<eps/4 and abs(test).max()<=.500000000001
            results.append(dict(model=m,eps=eps,rows=len(z),median_degree=np.median(metrics['degree']),
                max_state_l2=max(err),max_attention_tv=max(tv),max_success_relative_error=max(abs(p/ideal-1)),
                max_abs_signal=abs(test).max()))
    pd.DataFrame(results).to_csv(OUT/'row_replay_checks.csv',index=False)
if __name__=='__main__':
    replay()
    polynomial_table()
    print('Row replay and grid polynomial checks passed')
