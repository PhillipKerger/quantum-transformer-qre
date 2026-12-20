"""Frozen cross-family calibration and domain transfer. Full prefix, last-token scoring only."""
from assets import *
from experiment_data import input_hash
from resources import budget,loaded_cost
from transformers.models.gpt_neox import modeling_gpt_neox
from transformers.models.llama import modeling_llama
from transformers.models.opt import modeling_opt
import csv,time,numpy as np
from contextlib import contextmanager
from functools import partial
from unittest.mock import patch
N=CFG['context'];EPS=CFG['primary']['epsilon']
def csvout(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def cost(b,lo):
    bits=np.maximum(26,np.ceil(np.log2(b*13*math.pi*4/EPS))).astype(int)
    logc=np.empty_like(b);degrees=np.empty_like(b)
    for bit in np.unique(bits):
        i=bits==bit
        c=budget(N,b[i],lo[i],EPS,int(bit))
        logc[i]=loaded_cost(c,N,int(bit),'select512')['log10_loader_ccx']
        degrees[i]=c['degree']
    return logc,degrees,bits
class Intervention:
    def __init__(self,policy):
        self.name=policy
        self.t=float(policy[1:]) if policy.startswith('t') and not policy.startswith('top') else 1.
        self.k=int(policy[3:]) if policy.startswith('top') else None
        self.obs=[];self.n=0
    def att(self,module,query,key,value,attention_mask,scaling,dropout=0.,**kwargs):
        assert dropout==0 and not module.training and query.shape[-2:]==(N,64)
        assert attention_mask is not None and kwargs.get('head_mask') is None
        groups=query.size(1)//key.size(1)
        if groups>1:
            key=key.repeat_interleave(groups,dim=1);value=value.repeat_interleave(groups,dim=1)
        self.n+=1
        z=(query@key.transpose(-1,-2))*scaling
        z=z*self.t+attention_mask[:,:,:,:N]
        if self.k:
            vals,ix=z.topk(self.k,dim=-1)
            p=torch.zeros_like(z).scatter_(-1,ix,vals.softmax(-1))
        else:p=z.softmax(-1)
        if self.n==1:
            assert p[:,:,0,1:].abs().max().item()==0 and torch.allclose(p[:,:,-1].sum(-1),torch.ones_like(p[:,:,-1,0]),atol=1e-5)
        if self.t>0 and not self.k:
            qq=query[:,:,-1].double()*(scaling*self.t);kk=key.double()
            cen=kk-kk[:,:,:224].mean(2,keepdim=True)
            B=qq.norm(dim=-1)*cen.norm(dim=-1).amax(-1)
            a=(cen*qq[:,:,None,:]).sum(-1)
            lo=a.reshape(*B.shape,16,16).mean(-1).logsumexp(-1)+math.log(16.)
            assert torch.all(lo<=a.logsumexp(-1)+1e-9)
            self.obs.append(torch.stack([B,lo],dim=-1))
        return (p@value).transpose(1,2).contiguous(),p
    def opt(self,module,hidden_states,*args,**kwargs):
        assert kwargs.get('past_key_value') is None and kwargs.get('layer_head_mask') is None
        def heads(x):return x.view(len(x),N,module.num_heads,module.head_dim).transpose(1,2)
        q=heads(module.q_proj(hidden_states)*module.scaling)
        k=heads(module.k_proj(hidden_states));v=heads(module.v_proj(hidden_states))
        g,p=self.att(module,q,k,v,kwargs['attention_mask'],1.)
        return module.out_proj(g.reshape(*hidden_states.shape)),p,None
    def apply(self,m):
        if m=='opt':
            return patch.object(modeling_opt.OPTAttention,'forward',lambda mod,*a,**kw:self.opt(mod,*a,**kw))
        return patch.object(modeling_gpt_neox if m=='pythia' else modeling_llama,'eager_attention_forward',self.att)
def methods():
    return ['t'+str(float(t)) for t in CFG['candidate_t']]+['top'+str(k) for k in CFG['topk']]
def choices(rows):
    legal=[r for r in rows if r['delta']<=CFG['primary']['max_delta_nats'] and r['tv']<=CFG['primary']['max_tv']]
    a=min((r for r in legal if r['candidate'].startswith('top') or r['candidate']=='t1.0'),key=lambda r:(r['macs'],r['tv']))
    b=min((r for r in legal if r['log10_total'] is not None),key=lambda r:(r['log10_total'],r['tv']))
    return dict(classical=a['candidate'],centered=b['candidate'])
@torch.inference_mode()
def run(m,stage,policies):
    a=model(m);L=a.config.num_hidden_layers;H=a.config.num_attention_heads
    items=[x for x in json.loads((AS/'inputs.json').read_text()) if x['corpus']==stage]
    metadata=[x for x in json.loads((OUT/'anchors.json').read_text()) if x['corpus']==stage]
    for r,meta in zip(items,metadata):
        p=r['models'][m];z=meta['models'][m]
        assert input_hash(p['ids'])==z['prefix_sha256'] and p['target']==z['target'] and r['doc']==meta['doc']
    rows=[];ag=[];refs={};allobs={};maxerr=0.
    for policy in policies:
        recs=[];stats=[];t0=time.perf_counter()
        for start in range(0,len(items),4):
            sub=items[start:start+4]
            ids=torch.tensor([x['models'][m]['ids'] for x in sub])
            target=torch.tensor([x['models'][m]['target'] for x in sub])
            def logit():
                return a(ids,use_cache=False,return_dict=True).logits[:,-1].clone().double()
            if policy=='t1.0':refs[start]=logit()
            x=Intervention(policy)
            with x.apply(m):out=logit()
            assert x.n==L and torch.isfinite(out).all()
            ref=refs[start]
            if policy=='t1.0':
                maxerr=max(maxerr,float((ref-out).abs().max()))
                assert maxerr<=.0005,(m,maxerr)
            lp=out.log_softmax(-1);lr=ref.log_softmax(-1)
            ix=torch.arange(len(ids));tv=.5*(lp.exp()-lr.exp()).abs().sum(-1)
            if x.obs:
                raw=torch.stack(x.obs,dim=1).numpy()
                cc,degree,bits=cost(raw[:,:,:,0],raw[:,:,:,1])
                stats.append(np.stack([raw[...,0],raw[...,1],cc,degree,bits],axis=-1))
            for j,item in enumerate(sub):
                r=dict(model=m,corpus=stage,candidate=policy,doc=item['doc'],nll=-lp[j,target[j]].item(),
                       delta=(lr[j,target[j]]-lp[j,target[j]]).item(),tv=tv[j].item(),
                       agree=int(lp[j].argmax()==lr[j].argmax()),macs=0 if x.t==0 else L*H*64*(N+(x.k or N)))
                if x.obs:
                    c=cc[j];idx=np.unravel_index(c.argmax(),c.shape)
                    r.update(log10_total=np.logaddexp.reduce(c.ravel()*np.log(10))/np.log(10),max_bits=bits[j].max(),
                       biggest_layer=idx[0],biggest_head=idx[1],log10_median_row=np.median(c),degree_max=degree[j].max())
                rows.append(r);recs.append(r)
        if stats:allobs[policy]=np.concatenate(stats)
        summary=dict(model=m,corpus=stage,candidate=policy,n=len(recs),macs=recs[0]['macs'],native_max_abs_error=maxerr)
        for col in ['nll','delta','tv','agree']:summary[col]=float(np.mean([r[col] for r in recs]))
        summary['log10_total']=float(np.median([r['log10_total'] for r in recs])) if stats else None
        ag.append(summary)
        print(m,stage,policy,'delta TV ccx',*[round(summary[k],5) if summary[k] is not None else '-' for k in ['delta','tv','log10_total']],'sec',round(time.perf_counter()-t0,2),flush=True)
        csvout(f'{m}_{stage}.csv',rows)
    np.savez_compressed(OUT/f'{m}_{stage}.npz',**allobs,docs=np.array([r['doc'] for r in items]),cols=['B','lower','log10_ccx','degree','bits'])
    return ag
if __name__=='__main__':
    verify();lock={};cal=[]
    for m in MODELS:
        g=run(m,'wiki',methods());cal+=g;lock[m]=choices(g)
    csvout('calibration.csv',cal)
    save('locked.json',dict(choices=lock,protocol=sha(DIR/'protocol.json'),calibration=sha(OUT/'calibration.csv')))
    print('Locked',lock,flush=True)
    test=[]
    for m in MODELS:
        policies=list(dict.fromkeys(['t1.0','t0.0','t0.9',*lock[m].values()]))
        test+=run(m,'news',policies)
    csvout('news.csv',test)
