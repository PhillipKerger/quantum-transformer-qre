"""Paired cached Pythia forward passes, retaining aggregate metrics only."""
import sys,json,types,csv
from pathlib import Path
sys.path.insert(0,'Phase11D/src')
import experiment as e
import torch,numpy as np
from unittest.mock import patch
from contextlib import nullcontext
def rope(self,x,position_ids):
 d=self.inv_freq.numel()*2
 f=10000.**(-torch.arange(0,d,2,dtype=torch.float64)/d)
 z=position_ids.double().unsqueeze(-1)*f
 z=torch.cat([z,z],-1)
 return z.cos(),z.sin()
@torch.inference_mode()
def main():
 _,_,rows,meta=e.examples()
 assert meta==json.loads(Path('Phase11D/inputs/anchors11d.json').read_text())
 a=e.c.model('pythia'); b=e.c.model('pythia').double()
 b.gpt_neox.rotary_emb.forward=types.MethodType(rope,b.gpt_neox.rotary_emb)
 torch.set_num_threads(3)
 def run(model,ids,n):
  prior=model.gpt_neox(ids[:,:-1],use_cache=True).past_key_values
  x=e.Decode(n)
  with x.apply('pythia'):
   y=model(ids[:,-1:],past_key_values=prior,use_cache=True).logits[:,-1]
  assert y.dtype==next(model.parameters()).dtype and len(x.captured)==12
  return y.double().log_softmax(-1),torch.stack([r[-1] for r in x.captured],1).double()
 def sm(x,dim=None,**kw):
  assert x.dtype==torch.float64
  return x.softmax(dim)
 for n in e.NS:
  stats=[]
  for i in range(0,128,4):
   ids=torch.tensor([r['pythia'][0][-n:] for r in rows[i:i+4]])
   t=torch.tensor([r['pythia'][1] for r in rows[i:i+4]])
   lp,p=run(a,ids,n)
   with patch.object(torch.nn.functional,'softmax',sm): lq,q=run(b,ids,n)
   tv=(lp.exp()-lq.exp()).abs().sum(-1)/2
   diff=(p/p.sum(-1,keepdim=True)-q).abs().sum(-1)/2
   stats.append((tv.numpy(),diff.numpy(),(lp.argmax(-1)!=lq.argmax(-1)).numpy(),(lp[range(4),t]-lq[range(4),t]).numpy()))
   if i%32==0:print(n,i,flush=True)
  np.savez_compressed(f'Phase12/results/precision_{n}.npz',**{k:np.concatenate(v) for k,v in zip(['tv','rows','flip','delta'],zip(*stats))})
main()
