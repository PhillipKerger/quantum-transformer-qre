"""Re-evaluate high dynamic range sample polynomials at 80 decimal digits."""
from pathlib import Path
import csv
import mpmath as mp
import numpy as np
from oracle import rounded_diagonal
OUT=Path(__file__).resolve().parents[1]/'results'
mp.mp.dps=80
def run():
    checks=[]
    with open(OUT/'loader_checks.csv') as f:items=list(csv.DictReader(f))
    for name in ['distil','gpt2']:
        data=np.load(OUT/f'examples_{name}.npz')
        for row in items:
            if row['model']!=name or row['needs_high_precision']!='True':continue
            key=[row[k] for k in ['split','t','doc','layer','head']]
            idx=np.where(np.all(data['meta']==key,axis=1))[0].item()
            q=data['q'][idx].astype(float);k=data['k'][idx].astype(float)
            c=k[:224].mean(0) if row['strategy']=='frozen' else k.mean(0)
            diag,M=rounded_diagonal(q,k,c,26)
            s=mp.mpf(row['scale'])/2
            a=[mp.besseli(i,s)*mp.exp(-s)*(2 if i else 1) for i in range(int(row['degree'])+1)]
            def ev(x):
                x=mp.mpf(x);b1=mp.mpf(0);b2=mp.mpf(0)
                for coef in reversed(a[1:]):b1,b2=coef+2*x*b1-b2,b1
                return a[0]+x*b1-b2
            st=[ev(x) for x in diag];truth=[mp.exp(mp.mpf(x)*mp.mpf(row['t'])/16) for x in np.einsum('ij,j->i',k,q)]
            left=mp.norm(st);right=mp.norm(truth)
            error=float(mp.norm([p/left-r/right for p,r in zip(st,truth)]))
            assert error<.0005 and abs(error-float(row['float64_state_l2']))<1e-6
            checks.append({**{v:row[v] for v in ['model','t','doc','layer','head','strategy','float64_state_l2']},'high_precision_l2':error})
    with (OUT/'precision_recheck.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(checks[0]));w.writeheader();w.writerows(checks)
    print(len(checks),'rechecks, maximum error',max(x['high_precision_l2'] for x in checks))
if __name__=='__main__':run()
