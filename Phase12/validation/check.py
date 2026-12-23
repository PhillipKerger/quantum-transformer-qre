"""Fixed fresh news check. Run from repository root with Phase11D environment."""
import sys,json,random,hashlib,csv,math
from pathlib import Path
sys.path.insert(0,'Phase11D/src')
import experiment as e
import numpy as np,torch
d=Path(__file__).resolve().parent
seed=20261226
e.SEED=seed
e.SHOTS=(435,)
e.REPS=2
n=256
c=e.c
def cohort():
 c.verify()
 old=json.loads((c.AS/'inputs.json').read_text())+list(csv.DictReader(open('Phase11C/results/anchors.csv')))+json.loads(Path('Phase11D/inputs/anchors11d.json').read_text())
 seen={x['article_sha256'] for x in old}
 used={int(x['doc']) for x in old if x.get('corpus','news')=='news'}
 t={m:c.tokenizer(m) for m in c.MODELS}
 texts=c.pq.read_table(c.AS/'news.parquet',columns=['article'])['article'].to_pylist()
 rng=random.Random(seed)
 order=list(range(len(texts)));rng.shuffle(order)
 rows=[];docs=[]
 for j in order:
  if j in used:continue
  txt=texts[j];h=hashlib.sha256(txt.encode()).hexdigest()
  if h in seen or len(txt)<3000:continue
  enc={m:v(txt,return_offsets_mapping=True,verbose=False,add_special_tokens=False) for m,v in t.items()}
  maps={m:{a:i for i,(a,b) in enumerate(z['offset_mapping']) if i>=1024 and b>a and txt[a:a+1]==' ' and txt[a+1:a+2].isascii() and txt[a+1:a+2].isalpha()} for m,z in enc.items()}
  pool=sorted(set.intersection(*(set(v) for v in maps.values())))
  if not pool:continue
  cut=rng.choice(pool);row={}
  for m,z in enc.items():
   i=maps[m][cut];ids=z['input_ids'][i-n:i]
   assert t[m].encode(txt[:cut],add_special_tokens=False,verbose=False)[-n:]==ids
   row[m]=(ids,z['input_ids'][i])
  docs.append([j,h,cut]);rows.append(row);seen.add(h)
  if len(rows)==64:break
 assert len(rows)==64,len(rows)
 return rows,docs
@torch.inference_mode()
def main():
 rows,docs=cohort()
 print('fresh articles',len(rows),flush=True)
 for m in c.MODELS:
  a=c.model(m);allrows=[];pred=[]
  for i in range(0,len(rows),4):
   x,y,err,_=e.decode_batch(a,m,n,rows[i:i+4],i,True)
   pred.append(y[:,1:]);b=[]
   for q,k,v,p in x:
    k=k.double();k-=k[:,:,:224].mean(-2,keepdim=True)
    z=(k@q.unsqueeze(-1)).squeeze(-1);lz=z.logsumexp(-1)
    u=q.norm(dim=-1)*k.norm(dim=-1).amax(-1)
    blocks=k.unflatten(-2,(16,16))
    r=q.unsqueeze(-2)
    box=(torch.where(r>=0,blocks.amax(-2),blocks.amin(-2))*r).sum(-1).amax(-1)
    tight=torch.minimum(u,box)
    assert (tight>=z.amax(-1)-1e-8).all()
    b.append(torch.stack([u-lz,tight-lz,z.amax(-1)-lz],-1))
   allrows.append(torch.stack(b,1).numpy())
   if i%16==0:print(m,i,flush=True)
  np.savez_compressed(d/(m+'.npz'),docs=docs,pred=np.concatenate(pred),bounds=np.concatenate(allrows))
  del a
main()
