"""Paired frozen evaluation, reference checks and pre-gain perturbations."""
import argparse
import copy
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from design import CACHE,ESCAPE,GROUPS,LENGTHS,RESULTS,SEEDS,TASKS,controls,identifier,jobs
from laws import Law,build
from engine import configure
from evaluate import lm_windows,synth
from train import digest

KINDS = ("exact","taylor","mean")
FIELDS = ("nll","correct","tv","changed")
NOISE = (1e-10,1e-8,1e-6,1e-4,1e-2)
DIAG = ("score_norm","pmax","tv_uniform","score_min","gain","value_rms","mix_rms","post_gain_rms")
HERE = Path(__file__).resolve().parent


class Probe:
    def __init__(self):
        self.rows = []

    def __call__(self,z,out,v,gain):
        s = z[:,:,-1].double()
        p = s.softmax(-1)
        gain = torch.broadcast_to(torch.as_tensor(gain,device=z.device),out.shape[:-1]+(1,))
        g = gain[:,:,-1,0].double()
        pre = out[:,:,-1].double().square().mean(-1).sqrt()
        value = v.double().square().mean((-1,-2)).sqrt()
        self.rows.append(torch.stack((s.norm(dim=-1),p.amax(-1),.5*(p-1/s.size(-1)).abs().sum(-1),
                                      s.amin(-1),g,value,pre,pre*g),-1))


def metric(logits,y,ref,mask=None):
    a = logits.argmax(-1)
    ce = -logits.log_softmax(-1).gather(-1,y.unsqueeze(-1)).squeeze(-1)
    tv = .5*(logits.softmax(-1)-ref.softmax(-1)).abs().sum(-1,dtype=torch.float64)
    result = torch.stack((ce,a==y,tv,a!=ref.argmax(-1)),dim=-1)
    return result if mask is None else (result*mask.unsqueeze(-1)).sum(1)


def score(model,code,data,n,language):
    x,y,mask,doc,sizes = data
    b = 16 if language else min(256,65536//n)
    rows,probe = [],Probe()
    for i in range(0,len(y),b):
        ix = slice(i,i+b)
        batch = []
        for kind in KINDS:
            law = Law(code,kind,probe=probe if not i and kind=="exact" else None).bind(model)
            out = model(x[ix],law)
            if kind=="exact":
                ref = out
            batch.append(metric(out,y[ix],ref,None if mask is None else mask[ix]))
        rows.append(torch.stack(batch))
    values = torch.cat(rows,1).cpu().numpy()
    if not np.isfinite(values).all() or np.any(values[0,:,2:]!=0):
        raise ArithmeticError("Invalid paired evaluation")
    # One row per episode or article, no tokens exported.
    totals = np.zeros((len(KINDS),int(doc.max())+1,len(FIELDS)))
    for i,view in enumerate(totals):
        np.add.at(view,doc,values[i])
    diagnostics = np.empty((0,)) if not probe.rows else torch.stack(probe.rows).cpu().numpy()
    if not np.isfinite(diagnostics).all():
        raise ArithmeticError("Invalid diagnostics")
    return totals,np.bincount(doc,weights=sizes).astype(np.int64),diagnostics


def stress(model,code,data,task):
    x,y = data[:2]
    limit = 2 if task=="lm" else 128
    x,y = x[:limit],y[:limit]
    if task=="lm" and not bool(data[2][:limit].all()):
        raise ValueError("Padded stress batch")
    ref = model(x,Law(code).bind(model))
    double = copy.deepcopy(model).double()
    oracle = double(x,Law(code).bind(double))
    linear64 = double(x,Law(code,"taylor").bind(double))
    vals = {}
    def observe(name,logits,against=oracle):
        vals[name] = metric(logits.double(),y,against.double()).flatten(0,-2).mean(0)
    observe("fp64",oracle)
    observe("taylor64",linear64)
    observe("fp32",ref)
    observe("taylor32_vs_taylor64",model(x,Law(code,"taylor").bind(model)),linear64)
    del double
    with torch.autocast("cuda",dtype=torch.bfloat16):
        mixed = model(x,Law(code).bind(model))
    observe("amp",mixed)
    if code in ESCAPE:
        observe("naive",model(x,Law(code,"naive").bind(model)))
        with torch.autocast("cuda",dtype=torch.bfloat16):
            mixed = model(x,Law(code,"naive").bind(model))
        observe("naive_amp",mixed)
    # Pair identical normal draws across noise levels on the same model.
    if (task=="aligned" and code!="mean") or (task=="lm" and code=="SSgain"):
        for noise in NOISE:
            for repeat in range(4):
                rng = torch.Generator(device=x.device).manual_seed(40211+repeat)
                law = Law(code,noise=noise,generator=rng).bind(model)
                observe(f"noise_{noise:g}_{repeat}",model(x,law),ref)
    return list(vals),torch.stack(list(vals.values())).cpu().numpy()


def locate(job,seed):
    task,shape,code,amp = job
    if job in controls():
        folder = CACHE/("tight_models" if code=="SS" else "trained")
        key = f"{task}_{'guo' if code=='FF' else code}_{seed}"
    else:
        folder = CACHE/"boundary_models"
        key = identifier(job,seed)
    return folder/key


@torch.inference_mode()
def evaluate(job,seed,data,output,source):
    name = identifier(job,seed)
    prefix = locate(job,seed)
    path = output/(name+".npz")
    log = json.loads(prefix.with_suffix(".json").read_text())
    if job not in controls():
        from study import signature
        if log["training_source_sha256"] != signature():
            raise RuntimeError("Training source mismatch")
    task,shape,code,amp = job
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    model = build("paired" if task=="aligned" else task,shape,code)
    model.load_state_dict(torch.load(prefix.with_suffix(".pt"),map_location="cpu",weights_only=True))
    if digest(model)!=log["final_sha256"]:
        raise RuntimeError("Final checkpoint hash mismatch")
    if path.exists():
        with np.load(path) as f:
            if json.loads(str(f["run"]))!=log or str(f["source"])!=source:
                raise RuntimeError("Incompatible cached results")
        return
    model.cuda().eval()
    info = dict(run=json.dumps(log),modes=KINDS,fields=FIELDS,diagnostics=DIAG,
                lengths=list(data),source=source)
    for n,inputs in data.items():
        scores,sizes,probe = score(model,code,inputs,n,task=="lm")
        info.update({f"scores_{n}":scores,f"sizes_{n}":sizes,f"probe_{n}":probe})
        if n==256:
            info["checks"],info["stress"] = stress(model,code,inputs,task)
            if not np.isfinite(info["stress"]).all():
                raise ArithmeticError("Nonfinite precision comparison")
            primary = scores[0].sum(0)/sizes.sum()
    elapsed = perf_counter()-start
    info.update(eval_seconds=elapsed,peak_gib=torch.cuda.max_memory_allocated()/2**30)
    part = path.with_suffix(".part.npz")
    np.savez_compressed(part,**info)
    part.replace(path)
    print(name,"N=256",primary[:2].round(6).tolist(),round(elapsed,2),"s",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    groups = (*GROUPS,"controls")
    p.add_argument("--groups",nargs="+",choices=groups,default=groups)
    p.add_argument("--pilot",action="store_true",help="Only evaluate first seed in each group")
    args = p.parse_args()
    print(configure(),flush=True)
    output = CACHE/"boundary_eval_pilot" if args.pilot else RESULTS/"raw"
    output.mkdir(parents=True,exist_ok=True)
    paths = [HERE/f for f in ("assess.py","laws.py","design.py")]
    source = sha256("".join(p.read_text() for p in paths).encode()).hexdigest()
    todo = [j for g in args.groups for j in (controls() if g=="controls" else jobs(g))]
    for task in (*TASKS,"lm"):
        work = [j for j in todo if j[0]==task]
        if not work:
            continue
        data = {256:lm_windows(CACHE/"training_text")} if task=="lm" else {n:synth(task,n) for n in LENGTHS}
        for job in work:
            for seed in SEEDS[:1] if args.pilot else SEEDS:
                evaluate(job,seed,data,output,source)


if __name__=="__main__":
    main()
