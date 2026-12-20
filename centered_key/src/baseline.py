"""Matched classical score computation and real-amplitude state synthesis from known Q/K."""
from collections import Counter
import csv,time,platform
import numpy as np
from oracle import plan,tree,code,decode,amplitudes,ucry,circuit,simulate
from resources import OUT,BITS

def target(q,k,t):
    z=k@q*(t/8)
    y=np.exp(.5*(z-z.max()))
    return y/np.linalg.norm(y)

def angular_table(x):
    return [code(t,BITS) for t in tree(x)]

def fwht(x):
    vec=np.array(x,float).ravel().copy()
    n=len(vec);step=1
    while step<n:
        view=vec.reshape(-1,2,step)
        old=view[:,0].copy()
        view[:,0]+=view[:,1];view[:,1]=old-view[:,1]
        step*=2
    inds=np.arange(n)
    return vec[inds^(inds>>1)]/n

def prepare(x):
    return [fwht(decode(t,BITS)) for t in angular_table(x)]

def profile():
    result=[];checks=[];records=[]
    for kind in ['distil','gpt2']:
        data=np.load(OUT/f'examples_{kind}.npz')
        for i in [0,24]:
            q=data['q'][i].astype(float);k=data['k'][i].astype(float)
            split,t,doc,layer,head=data['meta'][i];t=float(t)
            c=k[:224].mean(0)
            a=target(q,k,t)
            angles=angular_table(a)
            gates=[]
            for j,ang in enumerate(angles):gates.extend(ucry(decode(ang,BITS),list(range(j)),j))
            naive=np.concatenate(prepare(a))*2
            np.testing.assert_allclose(naive,[v for op,wire,v in gates if op=='ry'],atol=1e-12)
            start=np.zeros(256);start[0]=1
            state=simulate(gates,8,start)
            ef=float(np.linalg.norm(state-a))
            assert ef<.001 and Counter(x[0] for x in gates)=={'ry':255,'cx':254}
            checks.append(dict(model=kind,split=split,t=t,doc=doc,layer=layer,head=head,ry=255,cx=254,wires=8,state_l2=ef))
            # Compile actual N=256, d=64 signal access. Count without exponential state-vector allocation.
            for cap in [512,None]:
                gate_seq,width,ctrl=circuit(q,k,c,BITS,True,cap)
                counts=Counter(g[0] for g in gate_seq)
                p=plan(256,64,BITS,cap)
                assert counts['ccx']==p['lookup_toffoli']+p['extra_control_toffoli'] and width==p['logical_peak_oracle']
                assert counts['ry']==p['ry']+p['extra_control_ry']
                records.append(dict(model=kind,split=split,t=t,doc=doc,layer=layer,head=head,
                                    cap=cap or 'unlimited',width=width,**counts))
                del gate_seq
        # Measure Python/NumPy kernels on a fixed CPU sample. Each path has data resident, no model inference.
        qs=data['q'].astype(float);ks=data['k'].astype(float)
        ts=data['meta'][:,1].astype(float)
        centers=ks[:,:224].mean(axis=1)
        def load_keys(i):
            kk=ks[i]-centers[i];r=np.linalg.norm(kk,axis=1)
            return angular_table(kk),code(np.arccos(np.clip(r/r.max(),0,1)),BITS)
        def append(i):
            kk=ks[i,-1]-centers[i]
            return angular_table(kk),np.linalg.norm(kk)
        def grouped(i):
            q=qs[i];yy=means[i]@q*(ts[i]/8)
            return np.logaddexp.reduce(yy)+np.log(16.)
        means=ks.reshape(len(ks),16,16,64).mean(2)
        paths={'exact_sqrt_probabilities':lambda i:target(qs[i],ks[i],ts[i]),
            'exact_and_direct_angles':lambda i:prepare(target(qs[i],ks[i],ts[i])),
            'rebuild_key_angles':load_keys,'append_direction_and_norm':append,'group_bound_cached_means':grouped}
        for name,fn in paths.items():
            for j in range(6):fn(j)
            times=[]
            for _ in range(9):
                start=time.perf_counter_ns()
                for j in range(len(ks)):fn(j)
                times.append((time.perf_counter_ns()-start)/(1000*len(ks)))
            result.append(dict(model=kind,path=name,median_us_per_row=np.median(times),min_us=min(times),
                 max_us=max(times),samples=len(ks),rounds=9,device=platform.machine(),numpy=np.__version__))
    for fn,rows in [('direct_checks',checks),('compiled_counts',records),('cpu_timings',result)]:
        with (OUT/(fn+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('Matched state circuits',len(checks),'full control compilations',len(records))
if __name__=='__main__':profile()
