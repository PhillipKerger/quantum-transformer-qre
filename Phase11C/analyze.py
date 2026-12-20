"""Rebuild all Phase 11C tables and check a paired document-level replication."""
from pathlib import Path
import os, json, numpy as np, pandas as pd
HERE=Path(__file__).resolve().parent
D=Path(os.environ.get('QC11C_OUTPUT',HERE/'results'))
seed=20261223
nboot=10000
def ci(x,stat='mean'):
    a=np.asarray(x,dtype=float)
    idx=np.random.default_rng(seed).integers(len(x),size=(nboot,len(x)))
    return np.quantile(getattr(np,stat)(a[idx],axis=1),[.025,.975])
def write(name,g):
    g.to_csv(D/(name+'.csv'),index=False,float_format='%.13g')
def build():
    f=json.loads((D/'records.json').read_text())
    d={k:pd.DataFrame(v) for k,v in f.items()}
    d['native']=pd.read_json(D/'native.json')
    for name,df in d.items():write(name,df)
    qual=[];cost=[];hybrid=[];precision=[];native=[]
    for (model,policy),g in d['quality'].groupby(['model','policy'],sort=False):
        a=dict(model=model,policy=policy,n=len(g))
        for k in ['nll','delta','tv','agree']:
            a[k]=g[k].mean()
            a[k+'_lo'],a[k+'_hi']=ci(g[k])
        a['passes_means']=a['delta']<=.10 and a['tv']<=.05
        a['passes_marginal_limits']=a['delta_hi']<=.10 and a['tv_hi']<=.05
        qual.append(a)
    for model,g in d['rows'].groupby('model',sort=False):
        a=dict(model=model,docs=len(g),max_shift_error=g.score_error.max(),max_tv_error=g.tv_error.max(),
               base_focus_worst=g.base_worst_is_focus.sum(),after_focus_worst=g.selected_worst_is_focus.sum())
        for k in ['base_B','diag_B','balanced_B','max_abs_score','base_degree','diag_degree','balanced_degree','base_logccx','diag_logccx','balanced_logccx',
                  'base_total','focus_only_total','diag_total','balanced_total','selected_total','base_drop_focus','focus_gain','total_gain']:
            a[k]=g[k].median()
        for k in ['base_total','selected_total','balanced_total']:
            a[k+'_p95']=g[k].quantile(.95)
        for k,x in [('paired_B_factor',g.base_B/g.balanced_B),('paired_total_log_gain',g.total_gain),
                    ('paired_focus_log_gain',g.focus_gain)]:
            a[k]=np.median(x)
            a[k+'_lo'],a[k+'_hi']=ci(x,'median')
        a['improved_docs']=int((g.total_gain>0).sum())
        a['degraded_docs']=int((g.total_gain<0).sum())
        cost.append(a)
        z=d['encoding'].query('model==@model')
        precision.append(dict(model=model,rows=g.n_heads.sum(),rows_above_0p001=g.fp32_rows.sum(),largest_row_TV=g.fp32_max.max(),
            row_gate='FAIL' if g.fp32_rows.sum() else 'PASS',max_rounding=z.error.max(),max_bound=z['bound'].max(),
            max_state_l2=z.state_l2.max(),max_direct_l2=z.direct_l2.max()))
        ng=d['native'].query('model==@model')
        native.append(dict(model=model,**{k:ng[k].median() for k in ['base_B','balanced_B','base_total','balanced_total','selected_total','direct_1','direct_4','direct_8','direct_16','direct_32']}))
    for (model,k),g in d['hybrid'].groupby(['model','direct'],sort=False):
        z=g.iloc[0];b=int(z.remaining_balanced);diag=int(z.remaining_diag)
        a=dict(model=model,direct_heads=k,base=int(z.remaining_base),diagonal=diag,balanced=b,
               log10_remaining_ccx=g.log_remaining.median() if b+diag+z.remaining_base>0 else np.nan,
               median_table_KiB=g.table_KiB.median(),direct_score_MAC=k*256*64,direct_Ry=k*255,direct_CX=k*254,
               new_query_key_transform_MAC=b*2*64**2,new_query_key_diagonal_mult=diag*128,
               cold_key_transform_MAC=b*256*64**2,cold_diagonal_mult=diag*256*64,
               dense_map_KiB=b*2*64**2*8/1024,group_lower_MAC=(b+diag+z.remaining_base)*16*64)
        hybrid.append(a)
    for fn,rr in [('quality_summary',qual),('cost_summary',cost),('hybrid_summary',hybrid),('precision_summary',precision),('native_summary',native)]:
        write(fn,pd.DataFrame(rr))
    print(pd.DataFrame(qual)[['model','policy','delta','tv','tv_lo','tv_hi','passes_means','passes_marginal_limits']].round(6).to_string(index=False))
    print(pd.DataFrame(cost)[['model','paired_B_factor','paired_B_factor_lo','paired_B_factor_hi','paired_total_log_gain','paired_total_log_gain_lo','paired_total_log_gain_hi','improved_docs','degraded_docs']].round(5).to_string(index=False))
if __name__=='__main__':build()
