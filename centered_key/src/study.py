"""Compare fixed centers, online updates and coherent access prices. Counts are per single signal or row."""
from resources import budget,loaded_cost,plan,OUT,BITS,EPS,LN10
import numpy as np
import pandas as pd
import json
def summary(x):
    return {f'{k}_{q}':float(y) for k,v in x.items() for q,y in zip(('p50','p95','max'),np.quantile(v,[.5,.95,1]))}
def writes(g,n):
    p=7*n//8
    fresh=64*sum(range(p+1,n+1))
    frozen=64*(n-p)+g.root_rewrites.to_numpy()
    return dict(fresh_updates=fresh,frozen_updates=frozen,records=g.record_count.to_numpy(),
       fold_writes=fresh/frozen,fold_including_prefill=(fresh+64*p)/(frozen+64*p),
       write_saving=1-frozen/fresh,incl_prefill_saving=1-(frozen+64*p)/(fresh+64*p))
def run():
    results=[];loads=[];paired=[];streams=[];raw=[];pre=[];stress=[]
    for model in ['distil','gpt2']:
        df=pd.read_csv(OUT/f'measurements_{model}.csv')
        assert not df.duplicated(['split','n','t','doc','layer','head']).any()
        for (split,n,t),g in df.groupby(['split','n','t']):
            n=int(n)
            meta=dict(model=model,split=split,n=n,t=t,rows=len(g))
            assert len(g)==(1440 if model=='distil' else 2880)
            assert np.all(g.logZ_group<=g.logZ+1e-8)
            assert np.all(g.logZ_group>=np.log(n)+g.mean_shift-1e-8)
            z=g.logZ.to_numpy()
            mu=g.mean_shift.to_numpy()
            loggroup=g.logZ_group.to_numpy()
            row_cost={}
            for how,shift,M in [('raw',0,g.raw_M),('fresh',mu,g.mean_M),('frozen',g.frozen_shift.to_numpy(),g.frozen_M)]:
                B=(g.qnorm_t*M).to_numpy()
                assert np.all(np.maximum(g.maximum-shift,shift-g.minimum)<=B+1e-7)
                for source,zlower in [('measured',z),('mean',np.log(n)+mu),('groups16',loggroup)]:
                    core=budget(n,B,zlower-shift)
                    q=core['log10_calls']
                    row_cost[how,source]=q
                    results.append({**meta,'center':how,'schedule':source,**summary(core)})
                    if n==256 and how=='frozen' and source in ['mean','groups16']:
                        for track in ['select','select512','unary','qram']:
                            extra=loaded_cost(core,n,BITS,track)
                            loads.append({**meta,'center':how,'schedule':source,'track':track,**summary(extra)})
                        sel=loaded_cost(core,n,BITS,'select')
                        rec=g[['model','split','n','t','doc','layer','head']].copy()
                        rec['schedule']=source
                        for k,v in {**core,**sel}.items():rec[k]=v
                        raw.append(rec)
                        if source=='mean':
                            for eps in [1e-2,1e-3,1e-4,1e-6]:
                                bits=BITS+int(np.ceil(np.log2(.001/eps)))
                                u=budget(n,B,zlower-shift,eps,bits)
                                pl=plan(n,64,bits)
                                stress.append({**meta,'eps':eps,'bits':bits,**summary(u),
                                    'lookup_ccx':pl['lookup_toffoli'],'peak_wires':pl['logical_peak_oracle']})
            for source in ['measured','mean','groups16']:
                r=row_cost['raw',source];f=row_cost['frozen',source];a=row_cost['fresh',source]
                change=f-a
                paired.append({**meta,'schedule':source,'fraction_frozen_better_raw':float(np.mean(f<r)),
                    'fraction_frozen_within_2x_fresh':float(np.mean(change<=np.log10(2))),
                    **summary(dict(log10_raw_over_frozen=r-f,log10_frozen_over_fresh=change,log10_mean_over_group=row_cost['frozen','mean']-row_cost['frozen','groups16']))})
            if n==256:
                ww=writes(g,n)
                pre.append({**meta,**summary(ww),'mean_frozen_updates':float(np.mean(ww['frozen_updates'])),
                  'fraction_no_refresh':float(np.mean(g.record_count==0))})
        s=pd.read_csv(OUT/f'stream_{model}.csv.gz')
        for t,g in s.groupby('t'):
            g=g.sort_values(['doc','layer','head','step_n'])
            assert np.all(g.step_n.to_numpy().reshape(-1,32)==np.arange(225,257))
            lz=np.log(g.step_n.to_numpy())+g.mean_shift.to_numpy()-g.frozen_shift.to_numpy()
            core=budget(256,(g.qnorm_t*g.frozen_M).to_numpy(),lz)
            logcalls=core['log10_calls'].reshape(-1,32)
            totals=np.logaddexp.reduce(logcalls*LN10,axis=1)/LN10
            upd=(g.record.to_numpy()*(g.step_n.to_numpy()-1)+64).reshape(-1,32).sum(1)
            match=df.query("split=='pilot' and n==256 and t==@t").sort_values(['doc','layer','head'])
            np.testing.assert_allclose(upd,2048+match.root_rewrites.to_numpy())
            pivot=(match.qnorm_t*match.frozen_M).to_numpy()
            np.testing.assert_allclose(core['scale'].reshape(-1,32)[:,-1],pivot,rtol=1e-11)
            assert np.all(g.logZ+1e-8>=np.log(g.step_n)+g.mean_shift)
            streams.append(dict(model=model,t=t,row_steps=len(g),prefix_trajectories=len(match),
                       **summary(dict(log10_calls_per_step=logcalls,log10_32step_calls=totals,
                       log10_peak_share=logcalls.max(1)-totals,updates=upd))))
    for name,rows in [('schedules',results),('loader_budget',loads),('strategy_pairs',paired),
            ('stream_summary',streams),('cache_updates',pre),('precision',stress)]:
        pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False,float_format='%.12g')
    pd.concat(raw).to_csv(OUT/'priced_rows.csv.gz',index=False,compression={'method':'gzip','mtime':0},float_format='%.12g')
    plans=[]
    for n in [64,256,512,1024,2048]:
        for b in [19,23,26,30,36]:
            for cap in ['unary',64,128,256,512,1024,'unlimited']:
                p=plan(n,64,b,cap if isinstance(cap,int) else None,cap=='unary')
                plans.append(dict(n=n,bits=b,lookup_cap=cap,**p))
    pd.DataFrame(plans).to_csv(OUT/'lookup_designs.csv',index=False)
    print('schedules',len(results),'priced cases',len(loads),'streamed queries',sum(x['row_steps'] for x in streams))
    print(pd.DataFrame(results).query("n==256 and t<1 and split=='pilot'")[['model','center','schedule','scale_p50','degree_p50','log10_calls_p50','log10_calls_p95']].to_string(index=False))
if __name__=='__main__':run()
