"""Use validation means only. Sum per-head costs on each document before quantiles."""
from common import *
import math, numpy as np,pandas as pd
from resources import budget,loaded_cost
def rowbits(eps,bmax):
    return max({.01:23,.001:26,.0001:30}[eps],math.ceil(math.log2(4*13*math.pi*bmax/eps)))
def logsum(x):
    return np.logaddexp.reduce(np.asarray(x)*np.log(10))/np.log(10)
def ci(x):
    rng=np.random.default_rng(CFG['seed']);x=np.array(x)
    return np.quantile(x[rng.integers(len(x),size=(CFG['bootstrap_reps'],len(x)))].mean(axis=1),[.025,.975])
def passes(g,tv):
    return (g.delta<=CFG['means']['max_nll_increase_nats'])&(g.tv<=tv)
def prepare(kind,split):
    df=pd.read_csv(OUT/f'pred_{kind}_{split}.csv')
    a=np.load(OUT/f'signals_{kind}_{split}.npz')
    obs=pd.DataFrame(a['data'],columns=a['cols'])
    L=6 if kind=='distil' else 12
    costs=[];summ=[];details=[]
    assert (obs.lower<=obs.logZ+1e-9).all()
    for (doc,t),g in obs.groupby(['doc','t']):
        assert len(g)==12*L and len(g.drop_duplicates(['layer','head']))==len(g)
        for eps in CFG['row_epsilon']:
            bits=rowbits(eps,obs.B.max())
            core=budget(N,g.B,g.lower,eps,bits)
            c=loaded_cost(core,N,bits,'select512')
            cc=c['log10_loader_ccx'];idx=np.argmax(cc);total=logsum(cc)
            costs.append(dict(model=kind,split=split,candidate='t'+str(float(t)),t=t,doc=int(doc),eps=eps,bits=bits,
                      wires=c['logical_oracle_wires'],deg_med=np.median(core['degree']),deg_max=max(core['degree']),
                      B_max=max(g.B),log10_row_med=np.median(cc),log10_total=total,log10_calls=logsum(core['log10_calls']),
                      log10_ry=logsum(c['log10_loader_ry']),worst_layer=int(g.layer.iloc[idx]),worst_head=int(g['head'].iloc[idx]),
                      largest_share=10**(max(cc)-total),log10_total_oracleZ=logsum(loaded_cost(budget(N,g.B,g.logZ,eps,bits),N,bits,'select512')['log10_loader_ccx'])))
    cost=pd.DataFrame(costs)
    for (name,eps),gg in cost.groupby(['candidate','eps']):
        row=dict(model=kind,split=split,candidate=name,eps=eps,bits=int(gg.bits.iloc[0]),wires=int(gg.wires.iloc[0]))
        for col in ['deg_med','deg_max','B_max','log10_row_med','log10_total','log10_calls','log10_ry','largest_share','log10_total_oracleZ']:
            row[col]=gg[col].median()
            row[col+'_p95']=gg[col].quantile(.95)
        details.append(row)
    for name,g in df.groupby('candidate'):
        r=dict(model=kind,split=split,candidate=name,mode=g['mode'].iloc[0],value=g.value.iloc[0],n=len(g),
               attention_macs=g.attention_macs.iloc[0],decoder_macs=g.attention_macs.iloc[0]+L*12*768**2+768*50257)
        for col in ('nll','delta','tv','agreement'):
            r[col]=g[col].mean()
            r[col+'_lo'],r[col+'_hi']=ci(g[col])
        gg=cost[(cost.candidate==name)&(cost.eps==CFG['primary_epsilon'])]
        if len(gg):
            assert sorted(gg.doc)==sorted(g.doc)
            for col in ('log10_total','log10_calls','log10_ry','largest_share','log10_total_oracleZ','log10_row_med'):
                r[col]=gg[col].median()
            r['log10_total_p95']=gg.log10_total.quantile(.95)
        summ.append(r)
    return pd.DataFrame(summ),pd.DataFrame(details),cost
def choose(frame):
    choices=[]
    for model,g in frame.groupby('model'):
        for tv in CFG['tv_sensitivity']:
            good=g[passes(g,tv)]
            for key,metric in [('classical','attention_macs'),('centered','log10_total')]:
                winner=good.dropna(subset=[metric]).sort_values([metric,'tv','candidate']).iloc[0]
                choices.append(dict(model=model,tv_cap=tv,route=key,candidate=winner.candidate,metric=metric,validation_cost=float(winner[metric])))
    return choices
def summarize(split):
    f,pr,c=[pd.concat(x,ignore_index=True) for x in zip(*(prepare(k,split) for k in MODELS))]
    f['pass_primary']=passes(f,CFG['means']['max_predictive_tv'])
    f['upper_limits_pass']=(f.delta_hi<=CFG['means']['max_nll_increase_nats'])&(f.tv_hi<=CFG['means']['max_predictive_tv'])
    f.to_csv(OUT/f'summary_{split}.csv',index=False)
    pr.to_csv(OUT/f'precision_{split}.csv',index=False)
    c.to_csv(OUT/f'document_cost_{split}.csv',index=False)
    if split=='validation':
        choices=choose(f)
        lock=dict(protocol=digest(ROOT/'protocol.json'),summary=digest(OUT/'summary_validation.csv'),choices=choices)
        save('locked.json',lock)
        print(pd.DataFrame(choices).to_string(index=False))
    else:
        lock=read('locked.json')
        assert lock['summary']==digest(OUT/'summary_validation.csv')
        a=pd.DataFrame(lock['choices']).merge(f,on=['model','candidate'],validate='many_to_one')
        a['meets_means']=passes(a,a.tv_cap)
        a['meets_upper_limits']=(a.delta_hi<=CFG['means']['max_nll_increase_nats'])&(a.tv_hi<=a.tv_cap)
        a.to_csv(OUT/'decision_test.csv',index=False)
        print(a[['model','tv_cap','route','candidate','delta','tv','meets_means','meets_upper_limits']].to_string(index=False))
if __name__=='__main__':summarize(sys.argv[1])
