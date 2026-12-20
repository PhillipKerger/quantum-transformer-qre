"""Warm CPU latency. Randomized within identical document and round, FP32, one token."""
from evaluate import *
from selection_light import selected
import platform
@torch.inference_mode()
def bench(kind,model,docs):
    rows=[];rng=random.Random(CFG['seed'])
    names={'t1.0',selected(kind,'centered'),selected(kind,'classical')}
    for doc,ids,y in get_batches(docs,1):
        setups={}
        for name,mode,v in configs():
            if name not in names:continue
            logits,c,_=forward(model,ids,mode,v,True)
            inp=ids[:,-1:]
            def call(c=c,inp=inp,mode=mode,v=v):
                return decode(model,inp,c,mode,v).softmax(-1)
            setups[name]=call
            for _ in range(3):out=call()
            assert float((out-logits.softmax(-1)).abs().sum())<4e-4
        for rep in range(7):
            order=sorted(names);rng.shuffle(order)
            for name in order:
                t0=time.perf_counter_ns()
                out=setups[name]()
                dt=(time.perf_counter_ns()-t0)/1e6
                rows.append(dict(model=kind,candidate=name,doc=doc[0],rep=rep,ms=dt,threads=torch.get_num_threads(),
                                 device=platform.machine(),torch=torch.__version__,batch=1))
    return rows
if __name__=='__main__':
    rows=[];summ=[]
    for kind in MODELS:
        model,groups=load(kind)
        rows.extend(bench(kind,model,groups['test']))
        del model
        for name in sorted(set(r['candidate'] for r in rows if r['model']==kind)):
            def bydoc(n):
                return np.array([np.median([r['ms'] for r in rows if r['model']==kind and r['candidate']==n and r['doc']==d[0]]) for d in groups['test']])
            vec=bydoc(name);rat=vec/bydoc('t1.0')
            summ.append(dict(model=kind,candidate=name,median_ms=np.median(vec),p25_ms=np.quantile(vec,.25),p75_ms=np.quantile(vec,.75),
                             paired_median_ratio=np.median(rat),faster_docs=(rat<1).sum(),documents=len(vec)))
            print(summ[-1],flush=True)
    write('timings.csv',rows);write('timing_summary.csv',summ)
