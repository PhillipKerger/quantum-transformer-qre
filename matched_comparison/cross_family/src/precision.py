"""Forward sensitivity to QK accumulation and softmax precision. Preserve FP32 projections, V and residuals."""
from run import *
class Higher(Intervention):
    def att(self,module,query,key,value,attention_mask,scaling,dropout=0.,**kwargs):
        assert self.k is None and not module.training and dropout==0
        self.n+=1
        g=query.size(1)//key.size(1)
        key=key.repeat_interleave(g,dim=1);value=value.repeat_interleave(g,dim=1)
        score=query.double()@key.double().transpose(2,3)
        p=(score*(self.t*scaling)+attention_mask[:,:,:,:N].double()).softmax(-1).float()
        return (p@value).transpose(1,2).contiguous(),p
@torch.inference_mode()
def rerun():
    rows=[]
    for m in MODELS:
        a=model(m)
        pol=json.loads((OUT/'locked.json').read_text())['choices'][m]['centered']
        data=[r for r in json.loads((AS/'inputs.json').read_text()) if r['corpus']=='news']
        for i in range(0,len(data),4):
            batch=data[i:i+4]
            ids=torch.tensor([d['models'][m]['ids'] for d in batch])
            def get(name,cls):
                x=cls(name)
                with x.apply(m):
                    l=a(ids,use_cache=False).logits[:,-1].double().log_softmax(-1)
                assert x.n==a.config.num_hidden_layers
                return l
            a32=get('t1.0',Intervention);a64=get('t1.0',Higher)
            p32=get(pol,Intervention);p64=get(pol,Higher)
            def tv(x,y):return float(.5*(x[j].exp()-y[j].exp()).abs().sum())
            for j,r in enumerate(batch):
                y=r['models'][m]['target']
                rows.append(dict(model=m,doc=r['doc'],candidate=pol,tv32=tv(a32,p32),tv64=tv(a64,p64),
                                 delta32=float(a32[j,y]-p32[j,y]),delta64=float(a64[j,y]-p64[j,y]),
                                 native_precision_tv=tv(a32,a64),selected_precision_tv=tv(p32,p64),
                                 tv64_vs_native32=tv(a32,p64),delta64_vs_native32=float(a32[j,y]-p64[j,y])))
        print(m,[(k,round(np.mean([v[k] for v in rows if v['model']==m]),7)) for k in list(rows[-1])[3:]],flush=True)
        csvout('precision_check.csv',rows)
        del a
if __name__=='__main__':rerun()
