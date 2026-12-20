"""Constructive smooth extension on the S16 input domain. Numeric Jackson checks at small m."""
import numpy as np
import pandas as pd
from scale_cost import smooth_qsvt
from study import OUT, EPS, quant

def jackson_coeff(b,r,m):
    # Approximate the convolution's Fourier coefficients via dense trapezoidal quadrature.
    length=1<<int(np.ceil(np.log2(128*m)))
    x=np.cos(np.arange(length)*(2*np.pi/length))
    v=(b*x-r)/2
    g=1+np.sign(v)*(-np.expm1(-abs(v)))
    f=np.fft.rfft(g).real[:2*m-1]/length
    tri=np.r_[np.arange(1,m+1,dtype=float),np.arange(m-1,0,-1,dtype=float)]
    power=np.fft.rfft(tri,n=length)
    w=np.fft.irfft(abs(power)**2,n=length)[:2*m-1]
    f[1:]*=2
    return f*w/w[0]

def check():
    rows=[]
    for b,r in [(2.,1.),(12.,4.),(32.,8.)]:
        for m in [32,128,512]:
            c=jackson_coeff(b,r,m)
            x=np.cos(np.linspace(0,np.pi,8193));v=(b*x-r)/2
            target=1+np.sign(v)*(-np.expm1(-abs(v)))
            p=np.polynomial.chebyshev.chebval(x,c)
            err=max(abs(p-target));bound=3*np.pi**2*((b/2)**2+b/2)/(8*m*m)
            assert err<=bound+1e-10 and max(abs(p))/4<=.5+1e-10
            rows.append(dict(b=b,r=r,m=m,degree=2*m-2,grid_error=err,analytic_bound=bound,
                             max_abs_signal=max(abs(p))/4))
    pd.DataFrame(rows).to_csv(OUT/'jackson_checks.csv',index=False)
def run():
    data=[]
    for model in ('distil','gpt2'):
        g=pd.read_csv(OUT/f'rows_{model}.csv').query('n==256 and condition=="useful"')
        b=(g.t*g.beta_S).to_numpy()
        r=np.minimum(b,g.overlap_raw.to_numpy()*(1+1e-5))
        assert (g['max']<=r).all() and (g['min']>=-r).all()
        for access,upper in [('QK_bound',r),('observed_max',np.maximum(0.,g['max'].to_numpy()))]:
            for eps in EPS:
                for mode in ('observed','lower_bound'):
                    z=g.logZ.to_numpy() if mode=='observed' else np.log(256)-np.minimum(b/16,r)
                    metrics=smooth_qsvt(256,b,z,upper,eps)
                    data.append(dict(model=model,eps=eps,Z_source=mode,domain=access,**quant(metrics)))
    df=pd.DataFrame(data)
    df.to_csv(OUT/'bounded_extension.csv',index=False,float_format='%.12g')
    print(df.query('eps==.001')[['model','domain','Z_source','log10_degree_p50','log10_L_fixed_p50','log10_calls_fixed_p50','log10_calls_fixed_p95']].to_string(index=False))
if __name__=='__main__':check();run()
