"""Paired, exploratory legacy analysis. There is no new test set in this file."""
from pathlib import Path
import csv, json, hashlib
import numpy as np
from floors import D, floor
def read(name):
    p=D/'inputs'/f'{name}.csv'
    digest=json.loads((D/'inputs/11C_manifest.json').read_text())[f'results/{p.name}']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
    with p.open() as f:return list(csv.DictReader(f))
def write(name,items):
    with (D/'results'/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(items[0]));writer.writeheader();writer.writerows(items)
def resample(x,ix):
    return np.quantile(x[ix],.95,axis=1)
def analyze():
    out=[];risk=[];counter=[]
    draws=np.random.default_rng(20261224).integers(64,size=(10000,64))
    ids=[x['doc'] for x in read('anchors')]
    assert len(set(ids))==64
    f=floor(256)
    for model in ('pythia','opt','smol'):
        h=sum(x['model']==model for x in read('heads'))
        for file,t in [('native',1),('rows',.925)]:
            rows={x['doc']:x for x in read(file) if x['model']==model}
            assert set(rows)==set(ids)
            vals=lambda k:np.array([float(rows[d][k]) for d in ids])
            b=vals('base_total');s=vals('selected_total')
            delta=s-b
            ci=np.quantile(resample(s,draws)-resample(b,draws),[.025,.975])
            def leave_one_out(a):
                return np.array([np.quantile(np.delete(a,i),.95) for i in range(64)])
            loo=leave_one_out(s)-leave_one_out(b)
            out.append(dict(model=model,t=t,heads=h,docs=len(ids),base_p50=np.median(b),selected_p50=np.median(s),
              base_p95=np.quantile(b,.95),selected_p95=np.quantile(s,.95),
              change_p95=np.quantile(s,.95)-np.quantile(b,.95),low=ci[0],high=ci[1],
              loo_min=loo.min(),loo_max=loo.max(),more_expensive=int((delta>1e-9).sum()),
              ties=int((abs(delta)<=1e-9).sum()),over_10x=int((delta>1).sum()),worst_increase=delta.max(),
              median_paired_change=np.median(delta),max_tv=vals('tv_encoding' if t==1 else 'tv_error').max()))
            for i,d in enumerate(ids):
                if delta[i]>1e-9:counter.append(dict(model=model,t=t,doc=d,base=b[i],selected=s[i],change=delta[i]))
            if t==1:
                for count in (0,1,4,8,16,32,h):
                    cost=s if not count else (vals(f'direct_{count}') if count<h else np.full(64,-np.inf))
                    # Sum direct-state Ry/CX and centered loader CCX only, in unit gate counts.
                    all_direct=h*f['direct_state_gates'];all_vector=h*f['classic_vector_ops']
                    total=np.logaddexp(cost*np.log(10),np.log(max(1,count)*f['direct_state_gates']) if count else -np.inf)/np.log(10)
                    if count<h:assert min(cost)>np.log10(f['min_loader_ccx']*(h-count))
                    else:assert np.allclose(total,np.log10(all_direct))
                    block=total-np.log10(all_direct)
                    risk.append(dict(model=model,n=256,t=t,heads=h,direct=count,remaining=h-count,
                        direct_gate_count=count*f['direct_state_gates'],direct_host_ops=count*f['direct_host_ops'],
                        all_direct_gates=all_direct,classic_vector_ops=all_vector,
                        min_log10_remaining_ccx=cost.min() if count<h else '',
                        median_log10_remaining_ccx=np.median(cost) if count<h else '',
                        p95_log10_remaining_ccx=np.quantile(cost,.95) if count<h else '',
                        median_log10_gate_ratio=np.median(block),min_log10_gate_ratio=block.min(),
                        lower_unit_gate_ratio=(f['min_loader_ccx']*(h-count)+count*f['direct_state_gates'])/all_direct,
                        b26_table_min_MiB=26*64*256*(h-count)/2**23))
    write('legacy_tail.csv',out);write('legacy_hybrid.csv',risk);write('legacy_regressions.csv',counter)
if __name__=='__main__':analyze()
