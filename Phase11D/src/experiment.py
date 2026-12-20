"""11D.1, from root of the original research repository. No weights or text exported."""
import os,sys,random,json,hashlib,math,zlib,base64,csv,time
sys.path.insert(0,'Phase11C')
import phase11c as c
import numpy as np, torch
from experiment_data import parse_articles,input_hash
from transformers import DynamicCache
from pathlib import Path
SEED=20261224
NS=(256,512,1024)
SHOTS=(64,435,15625)
REPS=2
MODES=['base','diag','balanced']
start=time.time()
def log(*a):print('LOG',int(time.time()-start),*a,flush=True)
def pack(name,v):
    d=base64.b64encode(zlib.compress(json.dumps(v,allow_nan=False,separators=(',',':')).encode(),9)).decode()
    print('BEGIN',name,len(d),hashlib.sha256(d.encode()).hexdigest(),flush=True)
    for i in range(0,len(d),2600):print('PAY',d[i:i+2600],flush=True)
    print('END',name,flush=True)
def examples():
    c.verify()
    old=json.loads((c.AS/'inputs.json').read_text())
    meta=json.loads((c.OUT/'anchors.json').read_text())
    assert len(old)==len(meta)==64
    for r,z in zip(old,meta):
        assert r['doc']==z['doc']
        for m in c.MODELS:assert input_hash(r['models'][m]['ids'])==z['models'][m]['prefix_sha256']
    extra=list(csv.DictReader(open('Phase11C/results/anchors.csv')))
    hs={x['article_sha256'] for x in old+extra};assert len(hs)==128
    tok={m:c.tokenizer(m) for m in c.MODELS}
    result=[];info=[]
    for corpus,col,count in [('wiki','text',32),('news','article',64)]:
        used={x['doc'] for x in old if x['corpus']==corpus}
        if corpus=='news':used.update(int(z['doc']) for z in extra)
        lines=c.pq.read_table(c.AS/(corpus+'.parquet'),columns=[col])[col].to_pylist()
        buf=[x[1] for x in parse_articles(lines)] if corpus=='wiki' else lines
        rng=random.Random(SEED+int(corpus=='news'))
        order=list(range(len(buf)));rng.shuffle(order);out=[]
        for idx in order:
            if idx in used:continue
            txt=buf[idx]
            if len(txt)<3000:continue
            sh=hashlib.sha256(txt.encode()).hexdigest()
            if sh in hs:continue
            e={m:t(txt,return_offsets_mapping=True,verbose=False,add_special_tokens=False) for m,t in tok.items()}
            w={m:{a:j for j,(a,b) in enumerate(z['offset_mapping']) if j>=1024 and b>a and txt[a:a+1]==' ' and txt[a+1:a+2].isascii() and txt[a+1:a+2].isalpha()} for m,z in e.items()}
            pool=sorted(set.intersection(*(set(y) for y in w.values())))
            if not pool:continue
            if corpus=='wiki':offsets=[rng.choice(pool)]
            else:
                first=[a for a in pool if min(y[pool[-1]]-y[a] for y in w.values())>=64]
                if not first:continue
                a=rng.choice(first);offsets=[a,rng.choice([b for b in pool if min(y[b]-y[a] for y in w.values())>=64])]
            for pos,cut in enumerate(offsets):
                data={};rec=dict(corpus=corpus,doc=idx,anchor=pos,char=cut,article_sha256=sh)
                for m,z in e.items():
                    j=w[m][cut];pre=z['input_ids'][j-1024:j]
                    assert tok[m].encode(txt[:cut],add_special_tokens=False,verbose=False)[-1024:]==pre
                    data[m]=(pre,z['input_ids'][j]);rec[m+'_position']=j;rec[m+'_sha']=input_hash(pre)
                out.append(data);info.append(rec)
            hs.add(sh)
            if len(out)==(1+(corpus=='news'))*count:break
        assert len(out)==(1+(corpus=='news'))*count
        log(corpus,len(out));result.append(out)
    return [x for x in old if x['corpus']=='wiki'],result[0],result[1],info
class Decode(c.Intervention):
    def __init__(self,n,K=0,seed=None):
        super().__init__('t1.0');self.size=n;self.K=K;self.rng=np.random.default_rng(seed)
        self.captured=[]
    def att(self,module,query,key,value,attention_mask,scaling,dropout=0.,**kw):
        assert not module.training and dropout==0 and query.shape[-2:]==(1,64) and key.size(-2)==self.size
        g=query.size(1)//key.size(1)
        if g>1:key=key.repeat_interleave(g,dim=1);value=value.repeat_interleave(g,dim=1)
        self.n+=1
        score=(query@key.transpose(-1,-2))*scaling
        if attention_mask is not None:
            mask=attention_mask[:,:,:,:self.size]
            assert not mask.any()
            score=score+mask
        p=score.softmax(-1)
        if self.K:
            prob=p.double().numpy();prob/=prob.sum(-1,keepdims=True)
            freq=self.rng.multinomial(self.K,prob)
            assert (freq.sum(-1)==self.K).all()
            p=torch.from_numpy(freq).to(dtype=query.dtype)/self.K
        else:self.captured.append((query[:,:,0].double()*scaling,key,value,p[:,:,0]))
        return (p@value).transpose(1,2).contiguous(),p
    def opt(self,module,hidden_states,past_key_value=None,attention_mask=None,layer_head_mask=None,output_attentions=False,position_ids=None,cache_position=None,**kw):
        assert layer_head_mask is None and past_key_value is not None
        def heads(x):return x.view(len(x),-1,module.num_heads,module.head_dim).transpose(1,2)
        q=heads(module.q_proj(hidden_states)*module.scaling);k=heads(module.k_proj(hidden_states));v=heads(module.v_proj(hidden_states))
        k,v=past_key_value.update(k,v,module.layer_idx,{'cache_position':cache_position})
        g,p=self.att(module,q,k,v,attention_mask,1.)
        return module.out_proj(g.reshape(*hidden_states.shape)),p,past_key_value
def decode_batch(a,m,n,rows,num,do_shots,check=False):
    ids=torch.tensor([r[m][0][-n:] for r in rows]);y=torch.tensor([r[m][1] for r in rows])
    core=a.gpt_neox if m=='pythia' else a.model
    prior=core(ids[:,:-1],use_cache=True,return_dict=True).past_key_values
    pairs=tuple((k,v) for k,v in prior)
    def forward():
        cache=DynamicCache.from_legacy_cache(pairs)
        lp=a(ids[:,-1:],past_key_values=cache,use_cache=True).logits[:,-1].double().log_softmax(-1)
        assert torch.isfinite(lp).all()
        return lp
    ref=forward()
    x=Decode(n)
    with x.apply(m):lp=forward()
    err=float((lp-ref).abs().max())
    assert err<.0005 and x.n==len(pairs),(err,x.n)
    full=None
    if check:
        hidden=core(ids,use_cache=False,return_dict=True).last_hidden_state[:,-1]
        v=a.get_output_embeddings()(hidden).double().log_softmax(-1)
        full=float(.5*(ref.exp()-v.exp()).abs().sum(-1).max())
    tests=[]
    if do_shots:
        j=torch.arange(len(rows))
        tests.append(torch.stack([-ref[j,y],torch.zeros(len(rows)),torch.ones(len(rows))],-1))
        for K in SHOTS:
            for r in range(REPS):
                draw=Decode(n,K,[SEED,c.MODELS.index(m),n,num,K,r])
                with draw.apply(m):alt=forward()
                assert draw.n==len(pairs)
                tests.append(torch.stack([ref[j,y]-alt[j,y],.5*(alt.exp()-ref.exp()).abs().sum(-1),(alt.argmax(-1)==ref.argmax(-1)).double()],-1))
    return x.captured,torch.stack(tests,1).numpy() if tests else None,err,full
def price(captured,params,n):
    # All matrices are built classically from native FP32 vectors, then evaluated in FP64.
    B=[];V=[];S=[];gap=[];tverr=[]
    for l,(q,k,v,p) in enumerate(captured):
        key=k.double();value=v.double();mass=p.double()
        mass=mass/mass.sum(-1,keepdim=True)
        norms=value.square().sum(-1)
        var=((mass*norms).sum(-1)-(mass.unsqueeze(-2)@value).squeeze(-2).square().sum(-1))/norms.amax(-1).clamp_min(1e-300)
        assert var.min()>=-1e-9 and var.max()<=1+1e-9
        V.append(var.clamp(0,1));bs=[];tvmax=0.
        for mode in MODES:
            u,y=c.apply_pair(q,key,tuple(t[l] for t in params),mode)
            y=y-y[:,:,:7*n//8].mean(-2,keepdim=True)
            b=u.norm(dim=-1)*y.norm(dim=-1).amax(-1)
            z=(y@u.unsqueeze(-1)).squeeze(-1)
            if mode=='base':
                ref=z.softmax(-1);gap.append((ref-mass).abs().sum(-1)/2)
                lo=(y.reshape(*b.shape,n//16,16,64).mean(-2)@u.unsqueeze(-1)).squeeze(-1).logsumexp(-1)+math.log(16.)
                assert (lo<=z.logsumexp(-1)+1e-8).all()
                S.append(lo)
            else:tvmax=max(tvmax,float(((z.softmax(-1)-ref).abs().sum(-1)/2).max()))
            assert (z.abs().amax(-1)<=b+1e-7).all()
            bs.append(b)
        assert tvmax<1e-7
        tverr.append(tvmax);B.append(torch.stack(bs,-1))
    flat=lambda a:torch.cat(a,dim=1).numpy()
    b=flat(B);lo=np.broadcast_to(flat(S)[...,None],b.shape)
    bits=np.maximum(26,np.ceil(np.log2(b*13*np.pi*4/c.EPS))).astype(int)
    logc=np.empty_like(b);deg=np.empty_like(b)
    for bit in np.unique(bits):
        ii=(bits==bit)
        budget=c.budget(n,b[ii],lo[ii],c.EPS,int(bit))
        cost=c.loaded_cost(budget,n,int(bit),'select512')
        logc[ii]=cost['log10_loader_ccx'];deg[ii]=budget['degree']
    assert np.isfinite(logc).all() and (logc>5).all()
    # Full precision on the Mac, compressed integer arrays for transport to the analysis script.
    return dict(cc=np.rint(logc*1e6).astype(np.int64),bits=bits.astype(np.uint8),degree=deg.astype(np.int64),
        variance=flat(V).astype(np.float32),gap=flat(gap).astype(np.float32)),max(tverr)
def encode(A):
    return {k:[str(v.dtype),list(v.shape),base64.b64encode(np.ascontiguousarray(v).tobytes()).decode()] for k,v in A.items()}
@torch.inference_mode()
def execute(models=c.MODELS,lengths=NS):
    assert c.EPS==.001
    old,cal,test,info=examples()
    pack('anchors',info)
    for m in models:
        a=c.model(m);params,iv,qs,ks=c.fit(a,m,old);del qs,ks
        log(m,'fitted',iv)
        for n in lengths:
            for tag,data in [('cal',cal),('test',test)]:
                batch=4;out={};errs=[];gap=[];tvs=[]
                for i in range(0,len(data),batch):
                    x,y,e,f=decode_batch(a,m,n,data[i:i+batch],i,tag=='test',i==0)
                    ret,tv=price(x,params,n);del x
                    if y is not None:ret['quality']=y
                    for k,v in ret.items():out.setdefault(k,[]).append(v)
                    errs.append(e);tvs.append(tv)
                    if f is not None:gap.append(f)
                    if (i+batch)%16==0:
                        A={k:np.concatenate(v) for k,v in out.items()}
                        pack(f'{m}_{n}_{tag}_{i+batch:03}',dict(data=encode(A),inverse=iv,patch=max(errs),full_gap=gap,transform=max(tvs)))
                        log(m,n,tag,i+batch,float(A['cc'].max()/1e6))
                        out={};gap=[];errs=[];tvs=[]
        del a,params
    log('Finished')
if __name__=='__main__':execute()
