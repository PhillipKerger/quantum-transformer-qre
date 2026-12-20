import sys,torch,types
# The local CPU eager workflow never invokes RPC. Avoid its import-time JIT file creation on a read-only machine.
if __import__('os').environ.get('QC_NO_RPC')=='1':
    stub=types.ModuleType("torch.distributed.nn.api.remote_module")
    class NoRPC:
        def __init__(self,*args,**kwargs): raise RuntimeError('RPC not used')
    stub.RemoteModule=NoRPC
    sys.modules[stub.__name__]=stub
sys.path.insert(0,"matched_comparison/cross_family/src")
from run import *
from pathlib import Path
import hashlib, os, time, random, contextlib, io, base64, zlib, csv, json
import pyarrow.parquet as pq
from experiment_data import input_hash
from oracle import rounded_diagonal, tree,amplitudes,code,decode,select_plan,plan
from baseline import prepare
import warnings
warnings.filterwarnings('error',category=RuntimeWarning)
from collections import Counter
SEED=20261223
NEW=64
T=.925
CAP=512
FOCUS={'pythia':(11,8),'opt':(4,6),'smol':(18,8)}
LOCK=json.loads((OUT/'locked.json').read_text())['choices']
assert all(LOCK[m]['centered']=='t0.925' for m in MODELS)
# Pre-specified candidates. Only the original 32 WikiText articles are used for fitting.
PROTOCOL=dict(seed=SEED,models=MODELS,new_docs=NEW,context=N,t=T,eps=EPS,focus=FOCUS,lock=LOCK,
 angle_bits='max(26,ceil(log2(4*13*pi*B/eps)))',terms=['base','diag','balanced'],
 hybrid_counts=[0,1,2,4,8,16,32],validation='WikiText-2 32 from Phase 11B',
 test='64 fresh CNN/DailyMail article rows, no old article IDs or content hashes',
 calibration='fixed regularized second moments over all 256 positions of 32 prefixes, eigensystem per query head',
 hybrid='validation median log CCX ranking after balancing, replace fixed top heads with direct preparation',
 reference='FP32 attention, conditional resource estimates on exact real inner products of FP32 Q/K',
 criterion='mean DeltaNLL <= 0.10 nat and mean predictive TV <= 0.05. Paired document percentile intervals, 10000 draws.')
def data():
    verify()
    old=json.loads((AS/'inputs.json').read_text())
    meta=json.loads((OUT/'anchors.json').read_text())
    assert len(old)==len(meta)==64
    for x,y in zip(old,meta):
        assert x['doc']==y['doc']
        for m in MODELS:assert input_hash(x['models'][m]['ids'])==y['models'][m]['prefix_sha256']
    used={d['doc'] for d in old if d['corpus']=='news'}
    hset={d['article_sha256'] for d in old}
    tok={m:tokenizer(m) for m in MODELS}
    news=pq.read_table(AS/'news.parquet',columns=['article'])['article'].to_pylist()
    rng=random.Random(SEED);order=list(range(len(news)));rng.shuffle(order)
    rows=[]
    for idx in order:
        if idx in used:continue
        txt=news[idx];sh=hashlib.sha256(txt.encode()).hexdigest()
        if sh in hset or len(txt)<900:continue
        e={m:t(txt,return_offsets_mapping=True,verbose=False,add_special_tokens=False) for m,t in tok.items()}
        choices={m:{a:j for j,(a,b) in enumerate(z['offset_mapping']) if j>=N and b>a and txt[a:a+1]==' ' and txt[a+1:a+2].isascii() and txt[a+1:a+2].isalpha()} for m,z in e.items()}
        pool=sorted(set.intersection(*(set(d) for d in choices.values())))
        if not pool:continue
        offset=rng.choice(pool);models={}
        for m,z in e.items():
            j=choices[m][offset];pre=z['input_ids'][j-N:j]
            assert tok[m].encode(txt[:offset],add_special_tokens=False,verbose=False)[-N:]==pre
            models[m]=dict(position=j,ids=pre,target=z['input_ids'][j],prefix_sha256=input_hash(pre))
        rows.append(dict(doc=idx,char=offset,article_sha256=sh,models=models));hset.add(sh)
        if len(rows)==NEW:break
    assert len(rows)==NEW
    return [d for d in old if d['corpus']=='wiki'],rows
class Capture(Intervention):
    def __init__(self,policy,collect=False):
        super().__init__(policy);self.collect=collect;self.samples=[]
    def att(self,module,query,key,value,attention_mask,scaling,dropout=0.,**kw):
        # Values depend on exactly the same FP32 operations as the frozen 11B path.
        r,p=super().att(module,query,key,value,attention_mask,scaling,dropout,**kw)
        if self.collect:
            kk=key.repeat_interleave(query.size(1)//key.size(1),dim=1)
            self.samples.append((query.detach().contiguous(),kk.detach().contiguous(),scaling*self.t,p[:,:,-1,:].clone()))
        return r,p
def each(ds,m):
    for i in range(0,len(ds),4):
        b=ds[i:i+4];yield b,torch.tensor([d['models'][m]['ids'] for d in b]),torch.tensor([d['models'][m]['target'] for d in b])
def predict(a,m,ids,policy):
    if policy=='native':return a(ids,use_cache=False).logits[:,-1].clone().double().log_softmax(-1),None
    x=Capture(policy,policy=='t0.925')
    with x.apply(m):v=a(ids,use_cache=False).logits[:,-1].clone().double().log_softmax(-1)
    assert x.n==a.config.num_hidden_layers and torch.isfinite(v).all()
    return v,x
def flat(x,whole=False):
    q=torch.stack([z[0] if whole else z[0][:,:,-1] for z in x.samples],1).double()
    k=torch.stack([z[1] for z in x.samples],1).double()
    q*=torch.tensor([z[2] for z in x.samples],dtype=torch.double).reshape(1,-1,*([1]*(q.ndim-2)))
    return q,k
def fit(a,m,ds):
    A=0;C=0;qs=[];ks=[]
    for g,ids,_ in each(ds,m):
        _,x=predict(a,m,ids,'t0.925')
        u,k=flat(x,True)
        y=k-k[:,:,:,:224].mean(-2,keepdim=True)
        A=A+(y.transpose(-1,-2)@y).sum(0)
        C=C+(u.transpose(-1,-2)@u).sum(0)
        qs.append(u[:,:,:,-1,:].clone());ks.append(k.float())
    A=A/(len(ds)*N);C=C/(len(ds)*N)
    def reg(V):
        return V+1e-6*V.diagonal(dim1=-2,dim2=-1).mean(-1)[...,None,None]*torch.eye(64,dtype=torch.double)
    A=reg(A);C=reg(C)
    d=(C.diagonal(dim1=-2,dim2=-1)/A.diagonal(dim1=-2,dim2=-1)).pow(.25)
    lam,P=torch.linalg.eigh(A)
    S=(P*lam.sqrt().unsqueeze(-2))@P.transpose(-1,-2)
    I=(P*lam.rsqrt().unsqueeze(-2))@P.transpose(-1,-2)
    R=S@C@S
    g,E=torch.linalg.eigh((R+R.transpose(-1,-2))/2)
    assert (g>0).all()
    X=(I@E)*g.pow(.25).unsqueeze(-2)
    Y=(S@E)*g.pow(-.25).unsqueeze(-2)
    err=float((X@Y.transpose(-1,-2)-torch.eye(64)).abs().max())
    assert err<1e-7
    return (d,X,Y),err,qs,ks
def apply_pair(q,k,params,mode):
    if mode=='base':return q,k
    d,X,Y=params
    if mode=='diag':return q/d,k*d.unsqueeze(-2)
    return (q.unsqueeze(-2)@Y).squeeze(-2),k@X
def matstats(q,k,params,mode):
    u,y=apply_pair(q,k,params,mode)
    c=y[:,:,:,:224].mean(-2,keepdim=True)
    v=y-c
    B=u.norm(dim=-1)*v.norm(dim=-1).amax(-1)
    gm=v.reshape(*B.shape,16,16,64).mean(-2)
    lo=(gm*u.unsqueeze(-2)).sum(-1).logsumexp(-1)+math.log(16.)
    cc,degree,bits=cost(B.numpy(),lo.numpy())
    z=(v@u.unsqueeze(-1)).squeeze(-1)
    assert (lo<=z.logsumexp(-1)+1e-8).all() and (z.abs().amax(-1)<=B+1e-7).all()
    return B.numpy(),lo.numpy(),cc,degree,bits,z
def logsum(x):
    return float(np.logaddexp.reduce(np.ravel(x)*np.log(10))/np.log(10))


from oracle import circuit
def stable_target(q,k,t):
    z=np.einsum('id,d->i',k,q)*(t/8)
    y=np.exp(.5*(z-z.max()))
    assert np.isfinite(y).all()
    return y/np.linalg.norm(y)
METHODS=['base','diag','balanced']
def select_heads(qs,ks,params):
    cc=[]
    for q,k in zip(qs,ks):
        cc.append(np.stack([matstats(q,k.double(),params,m)[2] for m in METHODS],-1))
    cube=np.concatenate(cc);med=np.median(cube,axis=0)
    idx=np.argmin(med,axis=-1)
    risk=med.min(-1)
    rank=np.argsort(-risk.ravel(),kind='stable')
    return idx,rank,med
def pick(arrs,choice):
    return np.take_along_axis(np.stack(arrs,-1),choice[None,:,:,None],axis=-1)[...,0]
def intervals(records,kind):
    D=np.array([r[kind] for r in records])
    return list(np.quantile(np.mean(D[np.random.default_rng(SEED).integers(len(D),size=(10000,len(D)))],axis=1),[.025,.975]))
def tv(x,y):
    return (x.softmax(-1)-y.softmax(-1)).abs().sum(-1)*.5
def sample_stats(m,idx,rank,params,x,docs):
    q,k=flat(x);l,h=FOCUS[m]
    H=q.shape[2];L=q.shape[1];M=L*H
    p32=torch.stack([z[3] for z in x.samples],dim=1).double()
    vals=[matstats(q,k,params,c) for c in METHODS]
    ref=vals[0][-1];p=ref.softmax(-1)
    raw=torch.stack(x.obs,1)
    assert float((raw[...,0]-torch.from_numpy(vals[0][0])).abs().max())<1e-7
    score_err=torch.stack([(v[-1]-ref).abs().flatten(1).amax(1) for v in vals]).amax(0)
    tv_err=torch.stack([tv(v[-1],ref).flatten(1).amax(1) for v in vals]).amax(0)
    assert float(tv_err.max())<1e-7
    gap=(p32-p).abs().sum(-1)*.5
    # Independently evaluate the exact algebra of 10D's signed-angle block at each focus head.
    recon=[]
    for method,v in zip(METHODS,vals):
        u,w=apply_pair(q[:,l:l+1,h:h+1],k[:,l:l+1,h:h+1],tuple(t[l:l+1,h:h+1] for t in params),method)
        for j,z in enumerate(v[-1][:,l,h].numpy()):
            a=u[j,0,0].numpy();e=w[j,0,0].numpy()
            B=v[0][j,l,h];bits=int(v[4][j,l,h])
            y,rad=rounded_diagonal(a,e,e[:224].mean(0),bits)
            score=float(np.abs(y*B-z).max())
            bound=B*13*np.pi/2.**bits
            assert score<=bound+1e-8 and bound<=EPS/4+1e-10
            r=stable_target(a,e,8.);candidate=np.exp(.5*B*(y-y.max()));candidate/=np.linalg.norm(candidate)
            amp=amplitudes([decode(code(ang,26),26) for ang in tree(r)])[0]
            recon.append(dict(model=m,doc=docs[j]['doc'],method=method,error=score,bound=bound,
                   state_l2=float(np.linalg.norm(candidate-r)),direct_l2=float(np.linalg.norm(amp-r))))
    rows=[];mix=[]
    chosen=pick([v[2] for v in vals],idx)
    bsel=pick([v[0] for v in vals],idx)
    bit=pick([v[4] for v in vals],idx)
    for j,doc in enumerate(docs):
        row=dict(model=m,doc=doc['doc'],score_error=float(score_err[j]),tv_error=float(tv_err[j]),
                 fp32_rows=int((gap[j]>EPS).sum()),fp32_max=float(gap[j].max()),n_heads=M,
                 max_abs_score=float(ref[j,l,h].abs().max()),lo=float(vals[0][1][j,l,h]),
                 exact_Z_log=float(ref[j,l,h].logsumexp(-1)))
        for method,v in zip(METHODS,vals):
            for nm,data in zip(['B','lb','logccx','degree','bits'],v[:5]):
                row[method+'_'+nm]=float(data[j,l,h])
            row[method+'_total']=logsum(v[2][j])
        row['selected_total']=logsum(chosen[j])
        row['base_worst_is_focus']=int(vals[0][2][j].argmax()==l*H+h)
        row['selected_worst_is_focus']=int(chosen[j].argmax()==l*H+h)
        row['focus_only_total']=logsum(np.where(np.arange(M)==l*H+h,vals[2][2][j].ravel(),vals[0][2][j].ravel()))
        row['base_drop_focus']=logsum(np.delete(vals[0][2][j].ravel(),l*H+h))
        row['focus_gain']=row['base_logccx']-row['balanced_logccx']
        row['total_gain']=row['base_total']-row['selected_total']
        row['max_bits_selected']=int(bit[j].max())
        row['focus_direct_gain']=row['base_total']-row['base_drop_focus']
        rows.append(row)
        # A fixed list from WikiText. Replacing one row preserves the ideal state, with different synthesis and host costs.
        for r in PROTOCOL['hybrid_counts']+[M]:
            rest=rank[r:];costs=chosen[j].ravel()[rest]
            tags=idx.ravel()[rest]
            mix.append(dict(model=m,doc=doc['doc'],direct=r,
                 log_remaining=logsum(costs) if len(rest) else None,
                 remaining_base=int((tags==0).sum()),remaining_diag=int((tags==1).sum()),
                 remaining_balanced=int((tags==2).sum()),direct_Ry=r*255,direct_CX=r*254,
                 direct_score_macs=r*64*N,table_KiB=float(bit[j].ravel()[rest].sum()*N*64/8192)))
    return rows,recon,mix
def measure(m,params,x):
    # Serial host proxy on captured arrays. Includes one append, angle conversion and a lower-bound lookup.
    q,k=flat(x);l,h=FOCUS[m]
    u=q[:,l,h].numpy();v=k[:,l,h].numpy();d,X,Y=[p[l,h].numpy() for p in params]
    def transform(a,b,name):
        if name=='base':return a,b
        if name=='diag':return a/d,b*d
        return np.einsum('i,ij->j',a,Y),np.einsum('...i,ij->...j',b,X)
    times=[]
    for name in METHODS+['direct']:
        cache=[]
        if name!='direct':
            for a,b in zip(u,v):
                uq,w=transform(a,b,name);c=w[:224].mean(0);w=w-c
                rad=np.linalg.norm(w,axis=1);B=np.linalg.norm(uq)*rad.max()
                bits=max(26,int(np.ceil(np.log2(B*13*np.pi*4/EPS))))
                cache.append((c,w.reshape(16,16,64).mean(1),rad[:-1],bits))
        def call(i,what):
            if name=='direct':return prepare(stable_target(u[i],v[i],8.))
            c,g,r,bits=cache[i]
            if what=='cold':
                a,w=transform(u[i],v[i],name);w=w-w[:224].mean(0)
                rr=np.linalg.norm(w,axis=1)
                return [code(ang,bits) for ang in tree(w)],code(np.arccos(np.clip(rr/rr.max(),0.,1.)),bits),w.reshape(16,16,64).mean(1)
            a,y=transform(u[i],v[i,-1],name)
            z=y-c;new=np.linalg.norm(z);R=r.max()
            phi=np.r_[r,new]/new if new>R else np.array([new/R])
            return [code(ang,bits) for ang in tree(z)],code(np.arccos(np.clip(phi,0.,1.)),bits),[code(ang,bits) for ang in tree(a)],np.logaddexp.reduce(np.einsum("nd,d->n",g,a))+np.log(16.)
        for what in (['query'] if name=='direct' else ['cold','append_query']):
            for i in range(len(u)):
                out=call(i,what)
                def healthy(z):
                    if isinstance(z,(list,tuple)):return all(healthy(z0) for z0 in z)
                    return bool(np.isfinite(z).all())
                assert healthy(out)
            us=[]
            for j in range(17):
                t0=time.perf_counter_ns()
                for i in range(len(u)):call(i,what)
                us.append((time.perf_counter_ns()-t0)/len(u)/1000)
            times.append(dict(model=m,method=name,step=what,median_us=float(np.median(us)),p25=float(np.quantile(us,.25)),p75=float(np.quantile(us,.75))))
    return times

def check_circuit(m,params,x):
    q,k=flat(x);l,h=FOCUS[m];out=[]
    for tag in ['base','balanced']:
        u,w=apply_pair(q[:,l:l+1,h:h+1],k[:,l:l+1,h:h+1],tuple(t[l:l+1,h:h+1] for t in params),tag)
        a=u[0,0,0].numpy();b=w[0,0,0].numpy();c=b[:224].mean(0)
        B=np.linalg.norm(a)*np.linalg.norm(b-c,axis=1).max()
        bits=max(26,int(np.ceil(np.log2(B*13*np.pi*4/EPS))))
        p=plan(256,64,bits,512)
        gates,width,_=circuit(a,b,c,bits,True,512)
        counts=Counter(g[0] for g in gates)
        assert counts['ccx']==p['lookup_toffoli']+p['extra_control_toffoli']
        assert counts['ry']==p['ry']+p['extra_control_ry'] and width==p['logical_peak_oracle']
        out.append(dict(model=m,method=tag,bits=bits,width=width,**counts))
        del gates
    return out


@torch.inference_mode()
def execute():
    wiki,news=data()
    F={'anchors':[{k:v for k,v in row.items() if k!='models'} for row in news],
       'heads':[],'rows':[],'quality':[],'encoding':[],'hybrid':[],'timings':[],'integrity':[],'circuits':[]}
    for m in MODELS:
        a=model(m);start=time.time()
        params,inv,qs,ks=fit(a,m,wiki)
        idx,rank,med=select_heads(qs,ks,params)
        L,H=idx.shape
        for r,i in enumerate(rank):
            l,h=divmod(int(i),H)
            F['heads'].append(dict(model=m,rank=r+1,layer=l,head=h,choice=METHODS[idx[l,h]],**{n:float(med[l,h,j]) for j,n in enumerate(METHODS)}))
        print('fit',m,'inverse',inv,'top',int(rank[0]),'elapsed',round(time.time()-start),flush=True)
        del ks,qs
        err=0.
        for bi,(docs,ids,y) in enumerate(each(news,m)):
            ref,_=predict(a,m,ids,'native')
            if bi==0:
                check,_=predict(a,m,ids,'t1.0')
                err=float((check-ref).abs().max());assert err<.0005
            for policy in [LOCK[m]['classical'],'t0.925']:
                lp,x=predict(a,m,ids,policy)
                for j,d in enumerate(docs):
                    F['quality'].append(dict(model=m,doc=d['doc'],policy=policy,
                       nll=float(-lp[j,y[j]]),delta=float(ref[j,y[j]]-lp[j,y[j]]),
                       tv=float(.5*(ref[j].exp()-lp[j].exp()).abs().sum()),agree=int(ref[j].argmax()==lp[j].argmax())))
                if policy=='t0.925':
                    rr,rc,mi=sample_stats(m,idx,rank,params,x,docs)
                    F['rows']+=rr;F['encoding']+=rc;F['hybrid']+=mi
                    if bi==0:
                        F['timings']+=measure(m,params,x)
                        F['circuits']+=check_circuit(m,params,x)
            if bi%8==7:print(m,(bi+1)*4,round(time.time()-start),flush=True)
        F['integrity'].append(dict(model=m,inverse_error=inv,native_max_logprob_error=err,docs=len(news)))
        del a
    assert len(F['rows'])==NEW*3
    return F
def packed(F):
    data=json.dumps(F,allow_nan=False,separators=(',',':')).encode()
    return base64.b64encode(zlib.compress(data,9)).decode()
if __name__=='__main__':
    data_out=execute()
    if os.environ.get('QC_STDOUT')=='1':
        s=packed(data_out)
        print('PAYLOAD',len(s),hashlib.sha256(s.encode()).hexdigest(),flush=True)
        for i in range(0,len(s),2400):print("PACK "+s[i:i+2400],flush=True)
        print('FINISHED',flush=True)
    else:
        dest=Path(os.environ.get('QC11C_OUTPUT','phase11c_results'))
        dest.mkdir(exist_ok=True)
        (dest/'records.json').write_text(json.dumps(data_out,allow_nan=False))
        (dest/'protocol.json').write_text(json.dumps(PROTOCOL,indent=2))
