"""Exploratory attribution and sensitivity. These are never used by selection.py."""
from selection import *
from selection_light import selected
def priced(kind,t,split):
    a=np.load(OUT/f'signals_{kind}_{split}.npz')
    d=pd.DataFrame(a['data'],columns=a['cols'])
    d=d[d.t==t].copy()
    d['slot']=(d.layer*12+d['head']).astype(int)
    core=budget(N,d.B,d.lower)
    price=loaded_cost(core,N,26,'select512')
    d['ccx']=price['log10_loader_ccx']
    d['ry']=price['log10_loader_ry']
    return d
def routing():
    rows=[];ranked=[];thresholds=[]
    for kind in MODELS:
        single=pd.read_csv(OUT/'one_row.csv')
        direct_us=single[single.model==kind].exact_and_direct_angles.iloc[0]
        for name in (selected(kind,'centered'),'t1.0'):
            t=float(name[1:])
            val=priced(kind,t,'validation');test=priced(kind,t,'test')
            rank=val.groupby('slot').ccx.median().sort_values(ascending=False)
            m=len(rank)
            for i,(slot,ccx) in enumerate(rank.items()):
                ranked.append(dict(model=kind,candidate=name,rank=i+1,layer=int(slot//12),head=int(slot%12),log10_median_validation=ccx))
            block=test.pivot(index='doc',columns='slot',values='ccx')[rank.index].values
            ry=test.pivot(index='doc',columns='slot',values='ry')[rank.index].values
            whole=np.array([logsum(d) for d in block])
            latency=pd.read_csv(OUT/'timing_summary.csv')
            ms=latency[(latency.model==kind)&(latency.candidate=='t1.0')].median_ms.iloc[0]
            for shots in (1,435,15625):
                thresholds.append(dict(model=kind,candidate=name,shots=shots,native_ms=ms,log10_cached_CCX_s_threshold=np.median(whole)+math.log10(shots*1000/ms),
                    log10_per_doc_p95_threshold=np.quantile(whole,.95)+math.log10(shots*1000/ms)))
            for r in (0,1,2,4,8,16,32,m):
                remaining=np.array([logsum(d[r:]) for d in block]) if r<m else None
                allry=[logsum(np.r_[d[r:],np.full(r,math.log10(255))]) for d in ry]
                rows.append(dict(model=kind,candidate=name,direct_heads=r,total_heads=m,extra_dense_score_macs=r*N*64,
                    direct_CX=r*254,direct_Ry=r*255,serial_host_estimate_us=r*direct_us,log10_all_ry_med=np.median(allry),
                    log10_remaining_CCX_med=np.median(remaining) if r<m else None,log10_paired_reduction_med=np.median(whole-remaining) if r<m else None,
                    validation_top_is_test_max_docs=int((block.argmax(1)==0).sum()),test_docs=len(block)))
    write('hybrid_routing.csv',rows);write('head_rank.csv',ranked);write('decoder_thresholds.csv',thresholds)
def pareto():
    f=pd.read_csv(OUT/'summary_validation.csv');rows=[]
    for kind in MODELS:
        for route,cost in [('classical','attention_macs'),('centered','log10_total')]:
            g=f[(f.model==kind)&f[cost].notna()]
            for _,r in g.iterrows():
                keys=['delta','tv',cost]
                z=g[keys].to_numpy(float);x=r[keys].to_numpy(float)
                dominated=np.any((z<=x).all(axis=1)&(z<x).any(axis=1))
                rows.append(dict(model=kind,route=route,candidate=r.candidate,metric=cost,cost=r[cost],tv=r.tv,delta=r.delta,
                                 pass_primary=r.pass_primary,pareto=not dominated))
    write('frontier.csv',rows)
def samples():
    results=[]
    for kind in MODELS:
        df=pd.read_csv(OUT/f'replay_{kind}.csv')
        assert len(df)==18*17
        for (method,eps,shots),g in df.groupby(['method','eps','shots']):
            a=g.groupby('doc').mean(numeric_only=True)
            rec=dict(model=kind,candidate=selected(kind,'centered'),method=method,eps=eps,shots=shots,
                     n_documents=len(a),runs=g.rep.nunique(),max_state_l2=g.max_state_l2.max() if g.max_state_l2.notna().any() else None,
                     log10_CCX_med_all_runs=g.log10_ccx.median(),max_row_tv=g.max_row_tv.max())
            for k in ['delta','tv','tv_change','delta_change','agreement']:
                rec[k]=a[k].mean()
                rec[k+'_lo'],rec[k+'_hi']=ci(a[k])
            rec['meets_means']=rec['delta']<=.1 and rec['tv']<=.05
            results.append(rec)
    write('replay_summary.csv',results)
if __name__=='__main__':
    routing();pareto();samples()
