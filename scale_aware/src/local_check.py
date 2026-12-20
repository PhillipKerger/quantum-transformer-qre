"""Independent 80+ digit Taylor and LCU normalization checks on measured rows, using the Phase 8 venv."""
import csv,math
from pathlib import Path
import numpy as np
import mpmath as mp
OUT=Path(__file__).resolve().parents[1]/'results'
from scale_cost import estimate

def run():
    report=[]
    for kind in ['distil','gpt2']:
        with open(OUT/f'rows_{kind}.csv') as f:
            rows=[r for r in csv.DictReader(f) if r['n']=='256' and r['condition']=='useful']
        scores=np.load(OUT/f'useful_scores_{kind}.npz')['z'].reshape(-1,256)
        rad=np.array([float(r['overlap_raw'])*1.00001 for r in rows])
        for p in [0,.5,.95,1]:
            i=np.argsort(rad)[round((len(rows)-1)*p)]
            row=rows[i]
            z=scores[i]
            b=float(row['beta_S'])*float(row['t'])
            R=min(b,rad[i]);lz=float(row['logZ'])
            m=estimate(256,b,lz,1e-3,'LCU',radius=R)
            d=int(m['degree'])
            mp.mp.dps=max(80,math.ceil(R/math.log(10))+50)
            c=mp.mpf(16)+sum((mp.mpf(b)/2)**k/mp.factorial(k) for k in range(1,d+1))
            coeff=[1/mp.factorial(k) for k in range(d,-1,-1)]
            y=[mp.polyval(coeff,mp.mpf(v)/2) for v in z]
            yref=[mp.exp(mp.mpf(v)/2) for v in z]
            a=mp.norm(y);aref=mp.norm(yref)
            err=float(mp.norm([u/a-v/aref for u,v in zip(y,yref)]))
            logp=float(2*mp.log10(a/c))
            refp=float(2*mp.log10(aref/c))
            assert abs(refp-m['log10_success'])<1e-8 and err<.001/4
            report.append(dict(model=kind,sorted_radius_quantile=p,doc=row['doc'],layer=row['layer'],head=row['head'],
             R=R,degree=d,digits=mp.mp.dps,state_l2=err,log10_actual_success=logp,log10_reference_success=refp))
    with (OUT/'local_lcu_checks.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=report[0]);w.writeheader();w.writerows(report)
    print('High precision LCU checks',len(report))
if __name__=='__main__':run()
