"""Frozen real Q/K audit. A fixed scalar temperature ensures prefix-causal hidden states."""
import os,sys,csv,json,gzip,math,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
P8=ROOT.parent/'pretrained_evaluation'
P9=ROOT.parent/'normalization_sensitivity'
P10=ROOT.parent/'scale_aware'
sys.path.insert(0,str(P9/'src'))
os.environ['HF_HOME']=str(ROOT/'.cache')
from run_sweep import validate_assets,file_sha
from sensitivity_adapter import SensitivityGPT2
from experiment_data import parse_articles,choose_anchors,input_hash
import numpy as np
import torch,pyarrow.parquet as pq
from transformers import AutoModelForCausalLM,AutoTokenizer
SEED=20261220
def get_docs(kind,path,corpus):
    cfg=json.loads((P10/'results'/f'checks_{kind}.json').read_text())
    anchors=P8/'results/pilot20/anchors.json'
    assert file_sha(anchors)==cfg['anchors_sha256'] and file_sha(corpus)==cfg['corpus_sha256']
    pilot=json.loads(anchors.read_text())
    used={a['document_index'] for a in pilot}
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    articles=parse_articles(pq.read_table(corpus,columns=['text'])['text'].to_pylist())
    tokens=[(h,tok.encode(text,add_special_tokens=False,verbose=False)) for h,text in articles]
    remain=[(h,x if i not in used else []) for i,(h,x) in enumerate(tokens)]
    hold,_=choose_anchors(remain,1024,20,SEED)
    assert len({a['document_index'] for a in hold+pilot})==40
    meta=[]
    for a in pilot+hold:
        h,x=tokens[a['document_index']]
        j=a['target_position']
        assert h==a['title'] and a['target']==x[j] and a['ids']==x[j-1024:j]
        meta.append(dict(doc=a['document_index'],position=j,target=a['target'],prefix_sha256=input_hash(x[j-256:j])))
    mf=OUT/'anchors.json'
    if kind=='distil':mf.write_text(json.dumps(meta,indent=2)+'\n')
    else: assert json.loads(mf.read_text())==meta
    return pilot,hold

def analyze_keys(q,k,t,n,stream):
    # q,k: batch x heads x context x 64. A center fixed at 7N/8 permits incremental inserts.
    k=k.double()
    q=q.double()
    pre=7*n//8
    mu0=k[:,:,:pre].mean(2)
    avg=k.mean(2)
    frozen=k-mu0.unsqueeze(2)
    rad=frozen.norm(dim=-1)
    m0=rad[:,:,:pre].amax(2)
    peak=rad.cummax(dim=-1).values
    growth=peak[:,:,pre:]>peak[:,:,pre-1:-1]
    append=torch.arange(pre,n,dtype=torch.float64)
    # Insert counts for magnitude-angle tables. Each record triggers replacement of all prior magnitude angles.
    refresh=(growth*append).sum(-1)
    def calc(j):
        zq=q[:,:,j-1,:]*(t/8)
        kk=k[:,:,:j,:]
        mean=kk.mean(2)
        z=(kk*zq[:,:,None,:]).sum(-1)
        top=z.amax(-1)
        zr=z.logsumexp(-1)
        raw_radius=kk.norm(dim=-1).amax(-1)
        qn=zq.norm(dim=-1)
        # A Jensen lower bound based on consecutive blocks of 16. No observed row scores used for scheduling.
        sums=kk[:,:,:j//16*16].reshape(*kk.shape[:2],j//16,16,64).sum(3)
        gp=(sums*zq[:,:,None,:]).sum(-1)/16+math.log(16)
        if j%16:
            rest=(kk[:,:,j//16*16:,:].mean(2)*zq).sum(-1)+math.log(j%16)
            gp=torch.cat([gp,rest[:,:,None]],dim=2)
        lb=gp.logsumexp(-1)
        r=dict(qnorm_t=qn,raw_M=raw_radius,mean_M=(kk-mean[:,:,None,:]).norm(dim=-1).amax(-1),
               frozen_M=peak[:,:,j-1],mean_shift=(zq*mean).sum(-1),frozen_shift=(zq*mu0).sum(-1),
               logZ=zr,logZ_group=lb,maximum=top,minimum=z.amin(-1))
        if j==n:r.update(initial_M=m0,root_rewrites=refresh,record_count=growth.sum(-1))
        return r
    data=calc(n)
    if stream:
        # Compute the steps in one vectorized pass. Only each step's own allowed prefix is visible.
        sq=q[:,:,pre:,:]*(t/8)
        dot=sq@k.transpose(-1,-2)
        prefix=torch.arange(pre+1,n+1)
        ok=torch.arange(n)[None,:]<prefix[:,None]
        lz=dot.masked_fill(~ok,-torch.inf).logsumexp(-1)
        means=k.cumsum(2)[:,:,pre:,:]/prefix[None,None,:,None]
        # At nonpowers of two, use a uniform 256-index register with padded logits masked by a flag.
        streamdata=dict(qnorm_t=sq.norm(dim=-1),frozen_M=peak[:,:,pre:],frozen_shift=(sq*mu0[:,:,None,:]).sum(-1),
                        mean_shift=(sq*means).sum(-1),logZ=lz,record=growth.to(torch.int64))
        assert torch.max(abs(lz[:,:,-1]-data['logZ']))<1e-8
        return data,streamdata
    return data,None

@torch.inference_mode()
def collect(kind):
    path,manifest,corpus,_=validate_assets(kind)
    controls=json.loads((P10/'results'/f'checks_{kind}.json').read_text())
    assert (manifest.get('revision') or manifest['model_revision'])==controls['revision']
    pilot,hold=get_docs(kind,path,corpus)
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,use_safetensors=True,trust_remote_code=False,
            attn_implementation='eager',torch_dtype=torch.float32).eval()
    ad=SensitivityGPT2(model)
    t0=.75 if kind=='distil' else .85
    ref={}
    with open(P10/'results'/f'rows_{kind}.csv') as f:
        for r in csv.DictReader(f):
            if r['condition'] in ('native','useful'):
                ref[int(r['n']),float(r['t']),int(r['doc']),int(r['layer']),int(r['head'])]=float(r['overlap_centered'])
    samples=[];example_q=[];example_k=[];checks=[];cached=[]
    def hook(li):
        def tap(module,inputs,out):
            b,n,_=out.shape
            q,k,_=out.split(768,-1)
            def heads(x):return x.reshape(b,n,12,64).transpose(1,2)
            q,k=heads(q),heads(k)
            data,steps=analyze_keys(q,k,t,n,stream)
            cached.append(({key:v.numpy() for key,v in data.items()},
                           None if steps is None else {key:v.numpy() for key,v in steps.items()}))
            if n==256 and li in [0,len(model.transformer.h)//2,len(model.transformer.h)-1] and off==0:
                for i in [0,1]:
                    for h in [0,5]:
                        samples.append((split,t,batch[i]['document_index'],li,h))
                        example_q.append(q[i,h,-1].numpy().copy())
                        example_k.append(k[i,h].numpy().copy())
        return tap
    hooks=[bl.attn.c_attn.register_forward_hook(hook(li)) for li,bl in enumerate(model.transformer.h)]
    with open(OUT/f'measurements_{kind}.csv','w',newline='') as f, gzip.open(OUT/f'stream_{kind}.csv.gz','wt',newline='') as sf:
        w=sw=None
        for split,docs in [('pilot',pilot),('heldout',hold)]:
            for n in ([64,256,512] if split=='pilot' else [256]):
                for t in ([t0,1.] if n==256 else [1.]):
                    stream=n==256 and split=='pilot'
                    err=[];losses=[];prefix_err=[]
                    for off in range(0,20,4):
                        batch=docs[off:off+4]
                        ids=torch.tensor([a['ids'][-n:] for a in batch])
                        cached.clear()
                        logits,_,_=ad.forward(ids,t=t,diagnostics=False)
                        assert len(cached)==len(hooks)
                        for i,a in enumerate(batch):
                            di=a['document_index']
                            losses.append(-float(logits[i].double().log_softmax(-1)[a['target']]))
                            for li,(st,steps) in enumerate(cached):
                                for h in range(12):
                                    row=dict(model=kind,split=split,n=n,t=t,doc=di,layer=li,head=h)
                                    if steps is not None:
                                        for j in range(32):
                                            sr={**row,'step_n':225+j,**{key:float(v[i,h,j]) for key,v in steps.items()}}
                                            if sw is None:
                                                sw=csv.DictWriter(sf,list(sr));sw.writeheader()
                                            sw.writerow(sr)
                                    row.update({key:float(v[i,h]) for key,v in st.items()})
                                    if split=='pilot':
                                        err.append(abs(row['mean_M']*row['qnorm_t']-ref[n,t,di,li,h]))
                                    if w is None:
                                        w=csv.DictWriter(f,list(row));w.writeheader()
                                    w.writerow(row)
                        if stream and off==0:
                            # Replay a shorter prefix. Cached initial means/radii must be identical at 224.
                            old=[st['initial_M'] for st,_ in cached]
                            cached.clear()
                            stream=False
                            ad.forward(ids[:,:224],t=t,diagnostics=False)
                            stream=True
                            prefix_err=[float(np.max(abs(o-new['mean_M']))) for o,(new,_) in zip(old,cached)]
                    check=dict(split=split,n=n,t=t,nll=float(np.mean(losses)),max_scale_error=max(err,default=None),
                               max_prefix_radius_error=max(prefix_err,default=None))
                    if split=='pilot':
                        native=next(v for v in controls['checks'] if v['n']==n and v['t']==t)
                        assert abs(check['nll']-native['nll'])<1e-5 and max(err)<1e-6,check
                    assert max(prefix_err,default=0)<.001,check
                    f.flush();checks.append(check);print(kind,check,flush=True)
    for h in hooks:h.remove()
    np.savez_compressed(OUT/f'examples_{kind}.npz',q=example_q,k=example_k,meta=np.array(samples,dtype=str))
    (OUT/f'checks_{kind}.json').write_text(json.dumps(dict(revision=controls['revision'],holdout_seed=SEED,
        corpus_sha256=file_sha(corpus),conditions=checks),indent=2)+'\n')
if __name__=='__main__':
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    for kind in ('distil','gpt2'):collect(kind)
