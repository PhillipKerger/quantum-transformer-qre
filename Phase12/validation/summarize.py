from pathlib import Path
import numpy as np, csv
d=Path(__file__).resolve().parent
idx=np.random.default_rng(20261227).integers(64,size=(10000,64))
docs=None
with (d/'validation.csv').open('w') as f:
 w=csv.writer(f)
 w.writerow('model delta lo hi TV loTV hiTV agreement pass rows old_gtN new_gtN old_sqrt_gtN new_sqrt_gtN improved median_log10_gain'.split())
 for m in ['pythia','opt','smol']:
  a=np.load(d/(m+'.npz'));q=a['pred'];b=a['bounds']
  if docs is None:docs=a['docs']
  assert np.array_equal(docs,a['docs']) and len(set(docs[:,1]))==64
  assert q.shape==(64,2,3) and np.isfinite(q).all() and np.isfinite(b).all()
  assert (b[...,1]<=b[...,0]+1e-8).all() and (b[...,1]>=b[...,2]-1e-8).all()
  x=q.mean(1);ci=np.quantile(x[idx].mean(1),[.025,.975],axis=0)
  row=[m,x[:,0].mean(),*ci[:,0],x[:,1].mean(),*ci[:,1],x[:,2].mean(),int(ci[1,0]<=.1 and ci[1,1]<=.05),b[...,0].size,*[(b[...,i]>z).sum() for z in [0,np.log(256)] for i in [0,1]],(b[...,1]<b[...,0]-1e-8).sum(),np.median(b[...,0]-b[...,1])/np.log(10)]
  print(*row);w.writerow(row)
