"""N=256, selected useful t. Compare empirical and prior Z schedules and a local-domain Taylor LCU."""
import numpy as np
import pandas as pd
from study import OUT,EPS,quant
from scale_cost import estimate,scenarios

def run():
    data=[]
    for kind in ['distil','gpt2']:
        g=pd.read_csv(OUT/f'rows_{kind}.csv').query('n==256 and condition=="useful"')
        n=256
        for name,b,lz,direct in scenarios(g):
            raw=np.minimum(g.overlap_raw.to_numpy()*(1+1e-5),b)
            if name=='matrix_S':
                assert (raw>=np.maximum(g['max'].abs(),g['min'].abs())).all()
            if name in ['overlap_centered','centered_row_l2']:
                lb=np.full_like(b,np.log(n))
            elif name=='range_diag':
                lb=np.logaddexp(b,np.log(n-1)-b)
            elif direct:lb=np.log(n)-b
            else:lb=np.log(n)-b/np.sqrt(n)
            for route in (['QSVT'] if direct else ['LCU','QSVT']):
                for local in ([False,True] if name=='matrix_S' and route=='LCU' else [False]):
                    radius=raw if local else None
                    bound=np.maximum(lb,np.log(n)-raw) if local else lb
                    assert (bound<=lz+1e-5).all()
                    for eps in EPS:
                        for mode,logz in [('observed',lz),('lower_bound',bound)]:
                            cost=estimate(n,b,logz,eps,route,direct,radius=radius)
                            data.append(dict(model=kind,access=name,route=route,eps=eps,Z_source=mode,
                                domain='QK_bound' if local else 'full',**quant(cost)))
    df=pd.DataFrame(data)
    df.to_csv(OUT/'operating_points.csv',index=False,float_format='%.12g')
    print(df.query('eps==1e-3 and access in ["matrix_S","range_diag","overlap_centered"]')[['model','access','route','Z_source','domain','degree_p50','log10_C_p50','log10_calls_fixed_p50','log10_calls_fixed_p95']].to_string(index=False))
if __name__=='__main__':run()
