"""Explicit unitary checks on small coherent circuits and full-dimensional classical loader checks."""
from pathlib import Path
import json,csv
from collections import Counter
import numpy as np
from scipy.special import softmax,logsumexp,ive
from oracle import circuit,simulate,dagger,qasm,rounded_diagonal,tree,code,decode,amplitudes,plan,ucry
from resources import OUT,EPS,BITS,budget

def toy():
    q=np.array([1.25,-.8,-.35,.6])
    k=np.array([[.4,1.,-1.2,.6],[.8,-.7,.9,-.2],[-.6,-.3,.1,1.],[-1.25,-.1,.35,-.7]])
    c=k.mean(0)
    b=5
    v,M=rounded_diagonal(q,k,c,b)
    analytic=(k-c)@q/(M*np.linalg.norm(q))
    info=[]
    for controlled in [False,True]:
        gates,w,ext=circuit(q,k,c,b,controlled)
        p=plan(4,4,b)
        counts=Counter(g[0] for g in gates)
        assert counts['ccx']==p['lookup_toffoli']+controlled*p['extra_control_toffoli']
        assert counts['ry']==p['ry']+controlled*p['extra_control_ry']
        prefix='controlled_' if controlled else ''
        (OUT/(prefix+'toy_oracle.qasm')).write_text(qasm(gates,w))
        ids=np.arange(4)*(1<<(w-2))
        initial=np.zeros(1<<w)
        vec=np.array([1.,-2.,3.,4.])/np.sqrt(30)
        if controlled:ids+=1<<(w-1-ext)
        initial[ids]=vec
        state=simulate(gates,w,initial)
        original=simulate(dagger(gates),w,state)
        if controlled:
            zero=np.zeros_like(initial)
            zero[ids-(1<<(w-1-ext))]=vec
            assert np.max(abs(simulate(gates,w,zero)-zero))<1e-12
        block=np.zeros((4,4));leak=0.
        for j,idx in enumerate(ids):
            inp=np.zeros_like(initial);inp[idx]=1.
            output=simulate(gates,w,inp)
            block[:,j]=output[ids]
            allowed=idx+np.arange(8)*(1<<(w-5))
            output[allowed]=0.
            leak=max(leak,np.linalg.norm(output))
        err=np.max(abs(block-np.diag(v)))
        rev=np.max(abs(initial-original))
        assert max(err,rev,leak)<1e-12
        info.append(dict(controlled=controlled,width=w,gate_counts=counts,max_block_error=err,max_inverse_error=rev,
                         max_wrong_index_or_dirty_scratch=leak,rounded_vs_ideal_max=float(max(abs(analytic-v)))))
    (OUT/'toy_verification.json').write_text(json.dumps(dict(query=q.tolist(),keys=k.tolist(),center=c.tolist(),
             bits=b,rounded_diagonal=v.tolist(),checks=info),indent=2)+'\n')
    print(info,flush=True)

def real_checks():
    records=[]
    for model in ['distil','gpt2']:
        data=np.load(OUT/f'examples_{model}.npz')
        for q,k,(split,t,doc,layer,head) in zip(data['q'].astype(float),data['k'].astype(float),data['meta']):
            factor=float(t)/8
            z=k@q*factor
            ref=np.sqrt(softmax(z))
            phi=tree(ref)
            # A classical dense state-preparation baseline, computed once per known query.
            direct=amplitudes([decode(code(x,BITS),BITS) for x in phi])[0]
            for strategy,c in [('fresh',k.mean(0)),('frozen',k[:224].mean(0))]:
                diag,M=rounded_diagonal(q,k,c,BITS)
                B=np.linalg.norm(q)*M*factor
                yc=(k-c)@q*factor
                score_err=np.max(abs(B*diag-yc))
                cap=B*13*np.pi/2**BITS
                assert score_err<=cap+1e-12
                mean=yc.mean()
                row=budget(256,np.array([B]),np.array([np.log(256)+mean]),EPS,BITS)
                deg=int(row['degree'][0])
                coeff=ive(np.arange(deg+1),B/2)
                coeff[1:]*=2.
                pol=np.polynomial.chebyshev.chebval(diag,coeff)/2
                ok=np.linalg.norm(pol)>0
                normalized=pol/np.linalg.norm(pol)
                rounded_err=np.linalg.norm(np.sqrt(softmax(B*diag))-ref)
                err=np.linalg.norm(normalized-ref)
                tv=.5*np.sum(abs(normalized**2-ref**2))
                # Double-precision replay can suffer cancellation for large B.
                records.append(dict(model=model,split=split,t=t,doc=doc,layer=layer,head=head,strategy=strategy,
                  scale=B,degree=deg,score_Linf=score_err,bound=cap,rounded_state_l2=rounded_err,
                  direct_l2=np.linalg.norm(direct-ref),float64_state_l2=err,float64_tv=tv,
                  needs_high_precision=bool(err>EPS/2 or not ok or B>36)))
    with (OUT/'loader_checks.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    print(len(records),'row checks',sum(r['needs_high_precision'] for r in records),'flagged for high precision')
if __name__=='__main__':toy();real_checks()
