"""Validate proposal counts and MSE on a balanced unit-row rank-one family."""
from pathlib import Path
import csv,math
import numpy as np
from rejection_sampling import guo_sampled_row

out=Path(__file__).resolve().parents[1]/'results'/'sampling.csv'
rng=np.random.default_rng(20261220);rows=[]
for n in (16,64,256,1024,2048):
    s=np.tile(np.array([[-1.,0.],[1.,0.]]),(n//2,1));I=np.eye(2);target=np.array([math.tanh(1/n),0.])
    for draws in (128,512):
        proposals=[];sq=[]
        for rep in range(64):
            result,info=guo_sampled_row(s,n-1,I,I,I,float(n),1/n,draws,rng)
            proposals.append(info['proposals']/draws);sq.append(float(np.sum((result-target)**2)))
        rows.append(dict(n=n,draws=draws,repetitions=64,proposal_mean=float(np.mean(proposals)),
                         proposal_theory=float(math.exp(1/n)/math.cosh(1/n)),proposal_bound=math.exp(2/n),
                         mse_empirical=float(np.mean(sq)),mse_theory=float((1-math.tanh(1/n)**2)/draws),mse_bound=1/draws))
with out.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('Sampling benchmark:',len(rows),'configurations,',sum(r['repetitions'] for r in rows),'runs')
for r in rows:
    if r['draws']==512:
        print(r['n'],f"proposals/accepted={r['proposal_mean']:.6f} (expected {r['proposal_theory']:.6f}); empirical MSE {r['mse_empirical']:.6g} (theory {r['mse_theory']:.6g})")
