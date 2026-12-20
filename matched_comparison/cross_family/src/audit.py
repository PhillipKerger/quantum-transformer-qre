"""Independent checks of the expensive head on the locked news trajectory."""
from run import *
from oracle import tree,amplitudes,code,decode,rounded_diagonal
class Observe(Intervention):
    def __init__(self,policy):
        super().__init__(policy)
        self.checks=[]
    def att(self,module,query,key,value,attention_mask,scaling,dropout=0.,**kwargs):
        out,p=super().att(module,query,key,value,attention_mask,scaling,dropout,**kwargs)
        q=query[:,:,-1].double()*(self.t*scaling)
        k=key.double().repeat_interleave(query.size(1)//key.size(1),dim=1)
        c=k[:,:,:224].mean(2)
        z=(q.unsqueeze(2)@k.transpose(2,3)).squeeze(2)
        shift=(q*c).sum(-1)
        raw=z
        z=z-shift.unsqueeze(2)
        invariance=(raw.softmax(-1)-z.softmax(-1)).abs().sum(-1)/2
        z32=(query[:,:,-1:]@key.repeat_interleave(query.size(1)//key.size(1),dim=1).transpose(2,3)).squeeze(2)*scaling*self.t
        score_diff=(z32.double()-raw).abs().amax(-1)
        B=self.obs[-1][...,0];lower=self.obs[-1][...,1]
        lz=z.logsumexp(-1);peak=z.abs().amax(-1)
        assert torch.all(lz>=lower-1e-8) and torch.all(peak<=B+1e-8)
        tv=(p[:,:,-1].double()-z.softmax(-1)).abs().sum(-1)/2
        qn=q.norm(dim=-1)
        angle=(k-c[:,:,None,:]).norm(dim=-1).amax(-1)
        self.checks.append(torch.stack([lz,peak,tv,qn,angle,invariance,score_diff],dim=-1))
        return out,p
@torch.inference_mode()
def audit(m,policy):
    a=model(m)
    data=[i for i in json.loads((AS/'inputs.json').read_text()) if i['corpus']=='news']
    observed=[];orig=[]
    for j in range(0,len(data),4):
        ids=torch.tensor([r['models'][m]['ids'] for r in data[j:j+4]])
        x=Observe(policy)
        with x.apply(m):a(ids,use_cache=False,return_dict=True)
        observed.append(torch.stack(x.checks,dim=1).numpy())
        orig.append(torch.stack(x.obs,dim=1).numpy())
    check=np.concatenate(observed);B,lo=np.moveaxis(np.concatenate(orig),3,0)
    archive=np.load(OUT/f'{m}_news.npz')
    np.testing.assert_allclose(B,archive[policy][...,0],atol=1e-7,rtol=2e-6)
    print(m,'distribution fp32 vs fp64',np.quantile(check[...,2],[.5,.95,.99,1]),'above .001',np.sum(check[...,2]>.001),'invariance',np.max(check[...,5]),'score error',np.max(check[...,6]),flush=True)
    assert np.all(check[...,5]<1e-9)
    assert np.isfinite(check).all()
    cc,d,bits=cost(B,lo)
    cce,_,_=cost(B,check[...,0])
    rows=[]
    for i,item in enumerate(data):
        l,h=np.unravel_index(cc[i].argmax(),cc[i].shape)
        lz,peak,tv,qn,M=check[i,l,h,:5]
        b=B[i,l,h];lb=lo[i,l,h];k=bits[i,l,h];deg=d[i,l,h]
        # Second evaluation of the fixed-point estimate using scalar logs in the tiny-amplitude regime.
        la=(lb-13*math.pi*b/(2.**k)-math.log(N)-b)*.5-math.log(2.)+math.log1p(-EPS/4)
        if la < -34:
            logL=math.log(math.acosh(4/EPS))-la
        else:
            ratio=math.acosh(4/EPS)/math.atanh(math.exp(la))
            logL=math.log(max(1,2*math.ceil((ratio-1)/2)+1))
        from oracle import plan
        p=plan(N,64,int(k),cap=512)
        alt=(logL+math.log((deg+1)*p['lookup_toffoli']+p['extra_control_toffoli']))/math.log(10)
        assert abs(alt-cc[i,l,h])<1e-8
        rows.append(dict(model=m,candidate=policy,doc=item['doc'],layer=l,head=h,B=b,qnorm=qn,key_radius=M,
                         score_maxabs=peak,score_ratio=b/peak,logZ= lz,lower=lb,
                         max_native_row_tv=check[i,:,:,2].max(),rows_above_eps=int((check[i,:,:,2]>EPS).sum()),rows_observed=int(B[i].size),max_shift_tv=check[i,:,:,5].max(),max_score_diff=check[i,:,:,6].max(),degree=deg,bits=k,log10_largest=cc[i,l,h],
                         log10_total=np.logaddexp.reduce(cc[i].ravel()*math.log(10))/math.log(10),
                         log10_total_exact_Z=np.logaddexp.reduce(cce[i].ravel()*math.log(10))/math.log(10),
                         log10_formula_difference=abs(alt-cc[i,l,h])))
    print(m,policy,'B/peak/TV',np.median([r['B'] for r in rows]),np.median([r['score_maxabs'] for r in rows]),check[...,2].max(),flush=True)
    return rows
if __name__=='__main__':
    lock=json.loads((OUT/'locked.json').read_text())
    rows=[]
    for m in MODELS:
        rows.extend(audit(m,lock['choices'][m]['centered']))
    csvout('worst_head.csv',rows)
