"""Exploratory tests after the main analysis. No classifier is retrained on news."""
from study import *
def sensitivity():
    oracle=[];bs=[];labels=[];sweep=[]
    for m in MODELS:
        for n in NS:
            a=np.load(D/'inputs'/f'{m}_{n}.npz')
            c=a['test_cc']/1e6;h=c.shape[1]
            r=rules(a['cal_cc']/1e6,m)['cap_tail']
            best=np.sort(c.min(-1),axis=1)
            feasible=np.sort(pick(c,r),axis=1)
            assert (best<=feasible+1e-7).all()
            for direct in (0,32,h//2,h-1):
                t=logsum(best[:,:h-direct])
                assert (t<=logsum(feasible[:,:h-direct])+1e-7).all()
                oracle.append(dict(model=m,n=n,direct=direct,heads=h,
                  min_position=t.min(),median_max2=np.median(worst(t)),p95_max2=q95(worst(t)),
                  min_log10_gate_ratio=np.logaddexp(t.min()*LN,np.log(direct*(2*n-3)) if direct else -np.inf)/LN-np.log10(h*(2*n-3))))
            x=a['test_quality'][:,1:].reshape(64,2,3,2,3).mean((1,3))
            for j,K in enumerate(SHOTS):
                for col,metric,threshold in ((1,'tv',.05),(0,'delta',.1)):
                    bs.append(x[:,j,col]);labels.append(dict(model=m,n=n,K=K,metric=metric,threshold=threshold))
    # Joint article bootstrap, fixed original standard errors, two-sided max absolute standardized deviations.
    x=np.stack(bs,axis=1);scale=x.std(axis=0,ddof=1)/8
    assert x.shape==(64,54) and np.all(scale>0)
    ix=np.random.default_rng(SEED).integers(64,size=(10000,64))
    freq=np.array([np.bincount(v,minlength=64) for v in ix])
    mu=x.mean(0)
    z=np.quantile(np.max(np.abs((freq@x/64-mu)/scale),axis=1),.95)
    for i,v in enumerate(labels):
        lo=mu[i]-z*scale[i];hi=mu[i]+z*scale[i]
        v.update(mean=mu[i],scale=scale[i],critical=z,lo=lo,hi=hi,upper_pass=int(hi<=v['threshold']))
    for n in NS:
        f=floor(n)
        for K in (1,64,435,15625):
            for w in (0.0001,.0005,.001,.01,.1,.25,.5,1.,10.):
                ratio=K*f['min_loader_ccx']*w/f['classic_vector_ops']
                sweep.append(dict(n=n,K=K,w=w,ratio=ratio,dominance_certified=int(ratio>=1)))
    write('hindsight.csv',oracle);write('joint.csv',labels);write('weight_grid.csv',sweep)
    print('Bootstrap multiplier',z)
    for K in SHOTS:
        for name in ['tv','delta']:
            a=[r for r in labels if r['K']==K and r['metric']==name]
            print(K,name,'min lower',min(r['lo'] for r in a),'max upper',max(r['hi'] for r in a),'pass',sum(r['upper_pass'] for r in a))
if __name__=='__main__':sensitivity()
