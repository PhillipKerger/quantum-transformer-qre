"""Classical numerical proxy with a policy-matched exact prefix cache.
Recompute current Q/K/V along the perturbed path. Sampling uses an ideal row as a separate control.
"""
from evaluate import *
from selection_light import selected
from oracle import rounded_diagonal
from poly import trunc

class Probe:
    def __init__(self,eps,bits,shots,seed):
        self.eps=eps;self.bits=bits;self.combine=shots<0;self.shots=abs(shots)
        self.rng=np.random.default_rng(seed)
        self.costs=[];self.errors=[];self.rowtv=[]
    def __call__(self,li,q,k,v):
        x=q[:,:,0].double().numpy()*(v/8)
        y=k.double().numpy()
        c=y[:,:,:224].mean(2)
        yc=y-c[:,:,None,:]
        b=np.linalg.norm(x,axis=-1)*np.linalg.norm(yc,axis=-1).max(-1)
        z=np.einsum('bhd,bhnd->bhn',x,yc)
        lo=np.logaddexp.reduce(z.reshape(*b.shape,16,16).mean(-1),axis=-1)+math.log(16.)
        core=budget(N,b,lo,self.eps,self.bits)
        price=loaded_cost(core,N,self.bits,'select512')
        self.costs.append(price['log10_loader_ccx']+math.log10(max(1,self.shots)))
        exact=np.exp(.5*(z-z.max(axis=-1,keepdims=True)))
        exact/=np.linalg.norm(exact,axis=-1,keepdims=True)
        result=np.zeros_like(z)
        for i,h in np.ndindex(b.shape):
            if self.shots and not self.combine:
                result[i,h]=self.rng.multinomial(self.shots,exact[i,h]**2)/self.shots
            else:
                diag,M=rounded_diagonal(x[i,h],y[i,h],c[i,h],self.bits)
                r=trunc(diag,b[i,h]/2,int(core['degree'][i,h]))
                r/=np.linalg.norm(r)
                err=np.linalg.norm(r-exact[i,h])
                assert err<self.eps,(err,self.eps)
                self.errors.append(err)
                result[i,h]=self.rng.multinomial(self.shots,r*r)/self.shots if self.combine else r*r
        self.rowtv.append(.5*np.abs(result-exact**2).sum(-1))
        return torch.as_tensor(result,dtype=q.dtype).unsqueeze(-2)
@torch.inference_mode()
def replay(kind,model,data):
    rows=[]
    choice=selected(kind,'centered')
    t=float(choice[1:])
    for bi,(docs,ids,y) in enumerate(get_batches(data)):
        native=forward(model,ids,'tau',1)[0]
        logits,cache,_=forward(model,ids,'tau',t,True)
        ideal=decode(model,ids[:,-1:],cache,'tau',t)
        for eps,bits,shots,reps in [(.01,23,0,1),(.001,26,0,1),(.0001,30,0,1),(.001,26,435,5),(.001,26,15625,5),(.001,26,-435,2),(.001,26,-15625,2)]:
            for rep in range(reps):
                ob=Probe(eps,bits,shots,CFG['seed']+100*bi+rep)
                out=decode(model,ids[:,-1:],cache,'tau',t,ob)
                ref=metrics(out,native,y)
                diff=metrics(out,ideal,y)
                costs=np.stack(ob.costs,axis=1).reshape(len(docs),-1)
                logtotal=np.logaddexp.reduce(costs*math.log(10),axis=1)/math.log(10)
                atv=np.stack(ob.rowtv,axis=1).reshape(len(docs),-1)
                errors=np.array(ob.errors).reshape(-1,len(docs),12).transpose(1,0,2) if ob.errors else None
                for i,doc in enumerate(docs):
                    rows.append(dict(model=kind,candidate=choice,doc=doc,method='sample_rounded' if shots<0 else ('sample_exact' if shots else 'rounded_poly'),
                                     eps=eps,bits=bits,shots=abs(shots),rep=rep,**ref[i],tv_change=diff[i]['tv'],delta_change=diff[i]['delta'],
                                     log10_ccx=logtotal[i],max_row_tv=atv[i].max(),
                                     max_state_l2=errors[i].max() if errors is not None else None))
        print(kind,bi,len(rows),'records',flush=True)
        write(f'replay_{kind}.csv',rows)
if __name__=='__main__':
    for knd in MODELS:
        m,groups=load(knd)
        replay(knd,m,groups['test'])
        del m
