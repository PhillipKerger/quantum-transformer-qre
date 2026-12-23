"""Run from repository root with the Phase 11D environment."""
import sys,json,math,time,os
from pathlib import Path
sys.path.insert(0,'Phase11D/src')
import experiment as e
import torch,numpy as np
D=Path('Phase12/results')
D.mkdir(exist_ok=True)
@torch.inference_mode()
def run():
 _,_,rows,meta=e.examples()
 assert meta==json.loads(Path('Phase11D/inputs/anchors11d.json').read_text())
 for m in ['pythia','opt','smol']:
  a=e.c.model(m)
  for n in e.NS:
   fn=D/f'{m}_{n}.npz'
   if fn.exists():continue
   blocks=[];pred=[]
   for i in range(0,len(rows),4):
    batch=rows[i:i+4]
    x,_,err,_=e.decode_batch(a,m,n,batch,i,False)
    rec=[]
    for q,k,v,p in x:
     k=k.double()
     k-=k[:,:,:7*n//8].mean(-2,keepdim=True)
     z=(k@q.unsqueeze(-1)).squeeze(-1)
     u=q.norm(dim=-1)*k.norm(dim=-1).amax(-1)
     hi=z.amax(-1);lo=z.amin(-1);lz=z.logsumexp(-1)
     assert (hi<=u+1e-7).all()
     mass=p.double();mass/=mass.sum(-1,keepdim=True)
     gap=(mass-z.softmax(-1)).abs().sum(-1)*.5
     rec.append(torch.stack([hi-lo,hi,lz,u,n*(hi-lz).exp(),math.log(n)+u-lz,gap],-1))
    blocks.append(torch.stack(rec,1).numpy())
    del x,k,v
    if i%32==0:print(m,n,i,round(time.time()-e.start),flush=True)
   data=np.concatenate(blocks)
   np.savez_compressed(fn,rows=data,fields=['range','maximum','logZ','U','Npmax','logG','gap'])
   print('saved',fn,data.shape,flush=True)
  del a
run()
