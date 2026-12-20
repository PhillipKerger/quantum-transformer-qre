"""Phase 11A. Single-row endpoints, inherited matrix-signal controls and conditional thresholds."""
from common import *
import numpy as np,pandas as pd,math
from resources import budget,loaded_cost
from scale_cost import estimate
from oracle import tree,code,decode,amplitudes
from baseline import target
def shots(n,eps,delta):
    if delta<=2*eps:raise ValueError('insufficient value tolerance')
    return (math.ceil((n-1)/(4*(delta-eps)**2)),math.ceil(1/(delta-2*eps)**2))
def threshold(ccx_log,host_us,copies,ry_ns,cx_ns):
    direct_sec=host_us*1e-6/copies+(255*ry_ns+254*cx_ns)*1e-9
    return ccx_log-np.log10(direct_sec)
def row():
    rows=[];mat=[];cross=[];direct=[];sample=[]
    times=pd.read_csv(CK/'results/cpu_timings.csv')
    for model in MODELS:
        old=pd.read_csv(CK/f'results/measurements_{model}.csv')
        hist=pd.read_csv(P10/f'results/rows_{model}.csv')
        for condition,g in hist[(hist.n==N)&hist.condition.isin(['SS','FF','useful','native'])].groupby('condition'):
            b=np.ones(len(g)) if condition in ('SS','FF') else (g.t*g.beta_S).to_numpy()
            for method in ('LCU','QSVT'):
                est=estimate(N,b,g.logZ.to_numpy(),route=method)
                mat.append(dict(model=model,split='design',condition=condition,route=method,rows=len(g),
                            B_med=np.median(b),degree_med=np.median(est['degree']),
                            log10_matrix_calls_med=np.median(est['log10_calls_fixed']),log10_matrix_calls_p95=np.quantile(est['log10_calls_fixed'],.95)))
        tm=times[times.model==model].set_index('path').median_us_per_row
        data=np.load(CK/f'results/examples_{model}.npz')
        for i,(q,k,meta) in enumerate(zip(data['q'],data['k'],data['meta'])):
            a=target(q.astype(float),k.astype(float),float(meta[1]))
            x=amplitudes([decode(code(ang,26),26) for ang in tree(a)])[0]
            direct.append(dict(model=model,split=meta[0],t=meta[1],doc=meta[2],layer=meta[3],head=meta[4],
                         l2=np.linalg.norm(x-a),tv=.5*np.abs(x*x-a*a).sum(),Ry=255,CX=254,logical_wires=8))
        for t,g in old[(old.n==N)&(old.split=='heldout')].groupby('t'):
            B=g.qnorm_t*g.frozen_M
            core=budget(N,B,g.logZ_group-g.frozen_shift)
            p=loaded_cost(core,N,26,'select512')
            ccx=np.median(p['log10_loader_ccx'])
            rec=dict(model=model,split='validation',t=t,n_rows=len(g),B_med=np.median(B),degree_med=np.median(core['degree']),
                     log10_calls_med=np.median(core['log10_calls']),log10_loader_ccx_med=ccx,
                     log10_loader_ccx_p95=np.quantile(p['log10_loader_ccx'],.95),log10_loader_ry_med=np.median(p['log10_loader_ry']),
                     loader_wires=p['logical_oracle_wires'],table_KiB=p['angle_table_KiB'],dense_score_macs=64*N,
                     dense_value_macs=64*N,direct_wires=8,direct_Ry=255,direct_CX=254,**tm.to_dict())
            rows.append(rec)
            for copies in (1,32,1024):
                for ry,cx in ((0,0),(1000,100),(10000,1000)):
                    cross.append(dict(model=model,t=t,same_query_copies=copies,assumed_direct_Ry_ns=ry,assumed_direct_CX_ns=cx,
                         log10_min_effective_CCX_per_second=threshold(ccx,tm.exact_and_direct_angles,copies,ry,cx)))
            for delta in (.01,.05,.1):
                kp,kv=shots(N,.001,delta)
                sample.append(dict(model=model,t=t,delta=delta,epsilon=.001,p_shots=kp,value_shots=kv,
                             log10_CCX_p_median=ccx+np.log10(kp),log10_CCX_value_median=ccx+np.log10(kv)))
    assert max(r['l2'] for r in direct)<=8*math.pi/2**26
    for file,rr in [('one_row',rows),('matrix_controls',mat),('crossover',cross),('direct_state',direct),('readout',sample)]:
        write(file+'.csv',rr)
    print('Checked',len(direct),'direct-state preparations. Max L2',max(r['l2'] for r in direct))
    print(pd.DataFrame(rows).iloc[:,:10].to_string(index=False))
if __name__=='__main__':row()
