"""Replay frozen Phase 9 trajectories and measure final-query scales on their own activations."""
import csv, json, math, os, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
P9=ROOT.parent/'normalization_sensitivity'
P8=ROOT.parent/'pretrained_evaluation'
sys.path.insert(0,str(P9/'src'))
os.environ['HF_HOME']=str(ROOT/'.cache')
from run_sweep import validate_assets,file_sha
from sensitivity_adapter import SensitivityGPT2,spectral_sq,input_scale_sq,nativ_denominator
import torch
import numpy as np
from transformers import AutoModelForCausalLM

def qk_scales(a):
    w=torch.cat([a.c_attn.weight.double(),a.c_attn.bias.double()[None]],0)
    mat=w.reshape(len(w),3,a.num_heads,a.head_dim).permute(1,2,0,3)
    return spectral_sq(mat)[:2].prod(0).sqrt()

@torch.inference_mode()
def capture(kind):
    tag='distil20' if kind=='distil' else 'gpt220'
    source=P9/'results'/tag
    cfg=json.loads((source/'config.json').read_text())
    path,manifest,dataset,_=validate_assets(kind)
    anchors=P8/'results/pilot20/anchors.json'
    assert file_sha(anchors)==cfg['anchor_source_sha256'] and manifest==cfg['checkpoint']
    assert file_sha(dataset)==cfg['dataset_sha256']
    docs=json.loads(anchors.read_text())
    assert len(docs)==20
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,use_safetensors=True,trust_remote_code=False,attn_implementation='eager',torch_dtype=torch.float32).eval()
    ad=SensitivityGPT2(model)
    separate=[qk_scales(b.attn) for b in model.transformer.h]
    prev={}
    for fold in [source,P9/'results'/(kind+'_refined256')]:
        with (fold/'paired.csv').open() as f:
            for row in csv.DictReader(f):
                prev[int(row['n']),row['condition'],int(row['document_index'])]=float(row['nll'])
    hooks=[]
    stored=[]
    spot=[]
    def hook(li):
        def measure(module,inputs,out):
            a=model.transformer.h[li].attn
            xx=inputs[0]
            b,n,_=xx.shape
            q,k,_=out.split(a.split_size,-1)
            def reshape(y):return y.reshape(b,n,a.num_heads,a.head_dim).transpose(1,2)
            # Use the same full score matmul as the adapter for exact last-row diagnostics.
            raw=(reshape(q)@reshape(k).transpose(-1,-2))[:,:,-1,:].contiguous()
            den=nativ_denominator(a)
            s2=input_scale_sq(xx,'S')[:,None]
            f2=input_scale_sq(xx,'F')[:,None]
            scales={'F':f2*ad.weights[li]['F'],'S':s2*ad.weights[li]['S'],'QK':s2*separate[li]}
            if mode in ('SS','FF'):
                denom=scales[mode[0]].float()
                z=raw/torch.nextafter(denom,torch.full_like(denom,float('inf')))[:,:,None]
            else:
                z=(raw/den)*t
            z=z.double()
            mean=z.mean(-1)
            center=z-mean[:,:,None]
            mx=z.amax(-1)
            mn=z.amin(-1)
            logz=z.logsumexp(-1)
            qnorm=reshape(q)[:,:,-1].double().norm(dim=-1)
            kk=reshape(k).double()
            kcenter=kk-kk.mean(-2,keepdim=True)
            multiplier=(1/denom.double() if t is None else t/den)
            overlap=qnorm*kcenter.norm(dim=-1).amax(-1)*multiplier
            if n==256 and mode=='useful':
                spot.append(z.numpy().copy())
            vals={'overlap_centered':overlap,'overlap_raw':qnorm*kk.norm(dim=-1).amax(-1)*multiplier,
                  'mean':mean,'min':mn,'max':mx,'logZ':logz,'l2':z.norm(dim=-1),
                  'centered_l2':center.norm(dim=-1),'half_range':(mx-mn)/2,
                  'beta_F':scales['F']/den,'beta_S':scales['S']/den,'beta_QK':scales['QK']/den,
                  'p_max':(mx-logz).exp(),'row_tv':.5*(z.softmax(-1)-1/n).abs().sum(-1)}
            stored.append({k:v.numpy() for k,v in vals.items()})
        return measure
    for li,bl in enumerate(model.transformer.h): hooks.append(bl.attn.c_attn.register_forward_hook(hook(li)))
    out=ROOT/'results'/f'rows_{kind}.csv'
    near,useful=(.00225,.75) if kind=='distil' else (.002,.85)
    checks=[]
    with out.open('w',newline='') as f:
        writer=None
        for n in (64,256,512,1024):
            scenarios=[('native',1.)]
            if n<1024:
                scenarios += [('SS',None),('FF',None)]
                if n==256:scenarios += [('near',near),('intermediate',.1),('mid',.5),('useful',useful)]
                elif kind=='distil':scenarios += [('useful',.8)]
            for mode,t in scenarios:
                label=mode if t is None else f'tau_{t:g}'
                losses=[];gap=[];tv_errors=[]
                for k in range(0,20,4):
                    batch=docs[k:k+4]
                    ids=torch.tensor([d['ids'][-n:] for d in batch])
                    assert ids.shape==(4,n)
                    stored.clear()
                    log,_,rec=ad.forward(ids,mode=mode if t is None else 'tau',t=1 if t is None else t)
                    assert len(stored)==len(rec)==model.config.n_layer
                    for i,d in enumerate(batch):
                        di=d['document_index']
                        loss=float(-log[i].double().log_softmax(-1)[d['target']])
                        losses.append(loss)
                        if n<1024:gap.append(abs(loss-prev[n,label,di]))
                        for li,vals in enumerate(stored):
                            for h in range(model.config.n_head):
                                r=dict(model=kind,n=n,condition=mode,t=t,doc=di,layer=li,head=h)
                                r.update({key:float(v[i,h]) for key,v in vals.items()})
                                tv_errors.append(abs(float(rec[li]['attention_tv'][i,h])-r['row_tv']))
                                if writer is None:
                                    writer=csv.DictWriter(f,list(r))
                                    writer.writeheader()
                                writer.writerow(r)
                f.flush()
                check=dict(n=n,condition=mode,t=t,nll=np.mean(losses),max_old_nll_error=max(gap,default=None),max_attention_tv_error=max(tv_errors))
                assert max(gap,default=0)<1e-4 and max(tv_errors)<1e-5,check
                checks.append(check)
                print(kind,check,flush=True)
    for h in hooks:h.remove()
    rows=np.stack(spot).reshape(5,len(hooks),4,model.config.n_head,256).transpose(0,2,1,3,4).reshape(20,len(hooks),model.config.n_head,256)
    np.savez_compressed(ROOT/'results'/f'useful_scores_{kind}.npz',z=rows,docs=[d['document_index'] for d in docs])

    (ROOT/'results'/f'checks_{kind}.json').write_text(json.dumps(dict(revision=(manifest.get('revision') or manifest['model_revision']),anchors_sha256=file_sha(anchors),corpus_sha256=file_sha(dataset),torch=torch.__version__,checks=checks),indent=2)+'\n')
if __name__=='__main__':
    torch.set_num_threads(4)
    torch.manual_seed(20261219)
    for kind in ['distil','gpt2']: capture(kind)
