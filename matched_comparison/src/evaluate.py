"""Frozen prefill at the candidate policy, cached last-token prediction and row access capture."""
from data11 import *
import time,random,math
from resources import budget,loaded_cost

def full_mask(n,mode,v):
    q=torch.arange(n)[:,None];k=torch.arange(n)[None,:]
    legal=k<=q
    if mode=='win':legal&=(k<4)|(k>q-v)
    return legal
def weights(z,mode,v):
    if mode=='top':
        vals,ix=z.topk(min(v,z.size(-1)),dim=-1)
        return torch.zeros_like(z).scatter_(-1,ix,vals.softmax(-1))
    return z.softmax(-1)
def split_heads(proj):
    B,L,_=proj.shape
    return tuple(x.reshape(B,L,12,64).transpose(1,2) for x in proj.split(768,dim=-1))
def update(block,h,g):
    r=h+block.attn.c_proj(g.transpose(1,2).reshape(*h.shape))
    return r+block.mlp(block.ln_2(r))

@torch.inference_mode()
def forward(model,ids,mode,v,capture=False):
    tr=model.transformer
    h=tr.wte(ids)+tr.wpe(torch.arange(ids.size(1))[None,:])
    causal=full_mask(ids.shape[1],mode,v)
    cache=[];obs=[]
    for block in tr.h:
        q,k,val=split_heads(block.attn.c_attn(block.ln_1(h)))
        if mode=='tau' and v==0:
            g=val.cumsum(-2)/torch.arange(1,ids.size(1)+1)[None,None,:,None]
        else:
            z=(q@k.transpose(-1,-2))/8
            if mode=='tau':z=z*v
            p=weights(z.masked_fill_(~causal,-torch.inf),mode,v)
            g=p@val
        if capture:
            if mode=='tau' and v==0:cache.append((None,val[:,:,:-1].sum(2,keepdim=True)))
            elif mode=='win':
                idx=list(range(4))+list(range(ids.size(1)-v,ids.size(1)-1))
                cache.append((k[:,:,idx].contiguous(),val[:,:,idx].contiguous()))
            else:cache.append((k[:,:,:-1].contiguous(),val[:,:,:-1].contiguous()))
        if mode=='tau' and v>0:
            # Data used by the same row-schedule contract as 10D. No exact logZ used to price it.
            x=q[:,:,-1].double()*(v/8);y=k.double()
            c=y[:,:,:224].mean(2);yc=y-c[:,:,None,:]
            b=x.norm(dim=-1)*yc.norm(dim=-1).amax(-1)
            grouped=(yc.reshape(len(ids),12,16,16,64).mean(3)*x[:,:,None,:]).sum(-1)
            lower=grouped.logsumexp(-1)+math.log(16.)
            true=(yc*x[:,:,None,:]).sum(-1).logsumexp(-1)
            assert torch.all(lower<=true+1e-9)
            obs.append(torch.stack([b,lower,true],dim=-1))
        h=update(block,h,g)
    logits=model.lm_head(tr.ln_f(h[:,-1]))
    return logits,cache,torch.stack(obs,dim=1).numpy() if obs else None

@torch.inference_mode()
def decode(model,token,cache,mode,v,hook=None):
    tr=model.transformer
    h=tr.wte(token)+tr.wpe.weight[N-1]
    for li,(block,(kp,vp)) in enumerate(zip(tr.h,cache)):
        q,k,val=split_heads(block.attn.c_attn(block.ln_1(h)))
        if mode=='tau' and v==0:g=(vp+val)/N
        else:
            k=torch.cat((kp,k),dim=2);val=torch.cat((vp,val),dim=2)
            if hook is not None:
                p=hook(li,q,k,v);g=p@val
            elif mode=='top':
                z=(q@k.transpose(-1,-2))/8
                vals,ix=z.topk(v,dim=-1)
                chosen=val.gather(2,ix.transpose(-1,-2).expand(-1,-1,-1,64))
                g=vals.softmax(-1)@chosen
            else:
                z=(q@k.transpose(-1,-2))/8
                if mode=='tau' and v!=1:z=z*v
                g=z.softmax(-1)@val
        h=update(block,h,g)
    return model.lm_head(tr.ln_f(h[:,0]))

def metrics(logits,ref,targets):
    lp=logits.double().log_softmax(-1);r=ref.double().log_softmax(-1)
    j=torch.arange(len(targets));nll=-lp[j,targets]
    return [dict(nll=float(a),delta=float(b),tv=float(c),agreement=int(d)) for a,b,c,d in zip(
        nll,nll+r[j,targets],.5*(lp.exp()-r.exp()).abs().sum(-1),lp.argmax(-1)==r.argmax(-1))]

def get_batches(rows,step=4):
    for i in range(0,len(rows),step):
        g=rows[i:i+step]
        yield [x[0] for x in g],torch.tensor([x[1] for x in g]),torch.tensor([x[2] for x in g])

def stage(kind,split,model,data):
    adapter=SensitivityGPT2(model)
    rows=[];signals=[];checks=[];refs={}
    methods=configs()
    if split=='test':
        lock=read('locked.json')
        assert lock['protocol']==digest(ROOT/'protocol.json')
        ids={c['candidate'] for c in lock['choices'] if c['model']==kind}|{'t1.0'}
        methods=[m for m in methods if m[0] in ids]
    for name,mode,v in methods:
        started=time.perf_counter();valdata=[]
        for docs,ids,y in get_batches(data):
            if mode in ('FF','SS'):
                logits,_,_=adapter.forward(ids,mode=mode,diagnostics=False)
                obs=None
            else:
                logits,cache,obs=forward(model,ids,mode,v,capture=True)
                cached=decode(model,ids[:,-1:],cache,mode,v)
                diff=(cached-logits).abs().max().item()
                pred_tv=(cached.double().softmax(-1)-logits.double().softmax(-1)).abs().sum(-1).max().item()/2
                assert pred_tv<.0002,(name,diff,pred_tv)
                checks.append(dict(candidate=name,doc0=docs[0],cache_max_abs_logit=diff,cache_max_tv=pred_tv))
            if name=='t1.0':
                r=model(ids,use_cache=False).logits[:,-1,:].clone()
                err=(r-logits).abs().max().item()
                assert err<.001,err
                checks[-1]['native_hf_max_logit']=err
                refs[docs[0]]=logits
            m=metrics(logits,refs[docs[0]],y)
            for j,doc in enumerate(docs):
                rec=dict(model=kind,split=split,candidate=name,mode=mode,value=v,doc=doc,
                         attention_macs=macs(mode,v,len(model.transformer.h)),**m[j])
                if obs is not None:
                    for l in range(obs.shape[1]):
                        for head,(b,lb,lz) in enumerate(obs[j,l]):
                            signals.append([doc,v,l,head,b,lb,lz])
                rows.append(rec);valdata.append(rec)
        print(kind,split,name,'nll/tv',*(round(np.mean([r[k] for r in valdata]),6) for k in ['nll','tv']),
              'sec',round(time.perf_counter()-started,1),flush=True)
        write(f'pred_{kind}_{split}.csv',rows)
    write(f'parity_{kind}_{split}.csv',checks)
    np.savez_compressed(OUT/f'signals_{kind}_{split}.npz',data=np.asarray(signals),
                        cols=['doc','t','layer','head','B','lower','logZ'])
    if split=='validation':
        old=json.loads((CK/f'results/checks_{kind}.json').read_text())
        for r in old['conditions']:
            if r['split']=='heldout' and r['n']==N:
                assert abs(r['nll']-np.mean([x['nll'] for x in rows if x['candidate']=='t'+str(float(r['t']))]))<2e-5
if __name__=='__main__':
    assert sys.argv[1] in ('validation','test')
    with torch.inference_mode():
        for kind in MODELS:
            model,groups=load(kind)
            stage(kind,sys.argv[1],model,groups[sys.argv[1]])
            del model
