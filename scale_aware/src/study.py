"""Summarize costs across measured rows and controlled synthetic stress tests."""
from pathlib import Path
import json,sys,math
import numpy as np
import pandas as pd
import scipy
from scale_cost import scenarios,estimate,degree,LN10
OUT=Path(__file__).resolve().parents[1]/'results'
EPS=(1e-2,1e-3,1e-4,1e-6)
def quant(values):
    return {k+'_'+q:float(val) for k,v in values.items() for q,val in zip(('p50','p95','max'),np.quantile(v,[.5,.95,1]))}
def run():
    summ=[]; audit=[]; focus=[]; logs=[]
    for kind in ['distil','gpt2']:
        checks=json.loads((OUT/f'checks_{kind}.json').read_text())
        df=pd.read_csv(OUT/f'rows_{kind}.csv')
        assert not df.duplicated(['n','condition','doc','layer','head']).any()
        assert df.doc.nunique()==20
        for (n,cond),g in df.groupby(['n','condition']):
            n=int(n)
            assert len(g)==(1440 if kind=='distil' else 2880)
            ck=next(x for x in checks['checks'] if x['condition']==cond and x['n']==n)
            meta=dict(model=kind,n=n,condition=cond,t=ck['t'],nll=ck['nll'],rows=len(g))
            assert np.all(g['max']-g['mean']<=g.overlap_centered+1e-4)
            assert np.all(g['mean']-g['min']<=g.overlap_centered+1e-4)
            assert np.all(g.beta_QK<=g.beta_S*(1+1e-6))
            assert np.all(g.beta_S<=g.beta_F*(1+1e-6))
            assert np.allclose(g.p_max,np.exp(g['max']-g.logZ))
            audit.append({**meta,**quant({k:g[k] for k in ('mean','logZ','p_max','l2','centered_l2','half_range','overlap_centered','beta_S','row_tv')}),
                'log10_Z_over_N_p05':np.quantile((g.logZ-np.log(n))/LN10,.05),
                'log10_Z_over_N_p50':np.quantile((g.logZ-np.log(n))/LN10,.5),
                'log10_Z_over_N_p95':np.quantile((g.logZ-np.log(n))/LN10,.95),
                'fraction_Z_over_N_outside_e':np.mean(np.abs(g.logZ-np.log(n))>1)})
            for name,b,lz,direct in scenarios(g):
                if not direct: 
                    shifted_norm=g.centered_l2 if name=='centered_row_l2' else g.l2
                    assert np.all(shifted_norm<=b+1e-5)
                for eps in EPS:
                    for route in (['QSVT'] if direct else ['LCU','QSVT']):
                        metrics=estimate(n,b,lz,eps,route,direct)
                        if name=='range_diag':
                            assert np.allclose(metrics['log10_success'],-np.log10(4*n*g.p_max))
                        summary={**meta,'access':name,'route':route,'eps':eps,**quant(metrics)}
                        # log of sum across heads and layers within each document, only as isolated-row work.
                        q=metrics['log10_calls_fixed']
                        totals=np.array([np.logaddexp.reduce(q[g.doc.to_numpy()==doc]*LN10)/LN10 for doc in g.doc.unique()])
                        summary.update(quant({'log10_sum_rows_by_doc':totals}))
                        summ.append(summary)
                        if n==256 and cond=='useful' and eps==1e-3:
                            rows=g[['model','doc','layer','head','n','condition','t']].copy()
                            rows['access']=name
                            rows['route']=route
                            for k,v in metrics.items():rows[k]=v
                            focus.append(rows)
            if n==256 and cond=='useful':print(kind,'rows',len(g),'eps counts',len(EPS),flush=True)
    pd.DataFrame(summ).to_csv(OUT/'resource_summary.csv',index=False,float_format='%.12g')
    pd.DataFrame(audit).to_csv(OUT/'scale_summary.csv',index=False,float_format='%.12g')
    pd.concat(focus).to_csv(OUT/'useful_costs.csv.gz',compression={'method':'gzip','mtime':0},index=False,float_format='%.12g')
    for n in [64,256,512,1024,2048]:
        # Unit-norm row with half positive and half negative entries, valid rank-one matrix.
        for eps in EPS:
            for b in np.unique(np.r_[1.,2.,4.,8.,16.,32.,64.,128.,256.,512.,1024.,2048.,1e4,1e5,1e6]):
                lz=np.log(n/2)+np.logaddexp(b/np.sqrt(n),-b/np.sqrt(n))
                for route in ['LCU','QSVT']:
                    m=estimate(n,b,lz,eps,route)
                    logs.append(dict(n=n,b=b,eps=eps,route=route,**{k:float(v) for k,v in m.items()},
                                      degree_fixed_abs_QSVT=int(degree(b/2,np.log(eps/8),'Chebyshev'))))
    pd.DataFrame(logs).to_csv(OUT/'synthetic_stress.csv',index=False,float_format='%.12g')
    print('Groups',len(summ),'stress',len(logs),'primary cost records',sum(len(x) for x in focus))
    print('Python',sys.version,'numpy',np.__version__,'pandas',pd.__version__,'scipy',scipy.__version__)
if __name__=='__main__':run()
