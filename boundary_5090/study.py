"""Train one resumable checkpoint per cell. Pilot never writes to the checkpoint cache."""
import argparse
from functools import partial
import gc
from hashlib import sha256
import json
from time import perf_counter

import torch

from design import CACHE, GROUPS, RESULTS, ROOT, SEEDS, SHAPES, identifier, jobs, key
from laws import build, Law
from decoder import CURRICULUM, LANGUAGE
from engine import init, Step, configure, schedule, training_stream
from synthetic import batch
from train import run, lm_data


def signature():
    files = ("boundary_5090/study.py", "boundary_5090/laws.py", "boundary_5090/design.py",
             "training_5090/train.py", "training_5090/decoder.py", "training_5090/synthetic.py",
             "training_5090/engine.py", "tight_5090/norms.py")
    return sha256("".join((ROOT/p).read_text(encoding="utf8") for p in files).encode()).hexdigest()


def spec(job):
    task,shape,code,amp = job
    attention = {"standard":"standard","FF":"guo"}.get(code)
    factory = partial(build,shape=shape,code=code)
    return factory, Law(code) if attention is None else attention


def proxy(job):
    task,shape,code,amp = job
    typ = "lm" if task=="lm" else "aligned"
    rule = {"FFcenter":"FFgain","SScenter":"SSgain","R1center":"R1center"}.get(code,code)
    if rule.startswith("R") and rule!="R1center":
        rule = "R1"
    return typ,shape,rule,amp


def pilot(job):
    task,shape,code,amp = job
    factory, law = spec(job)
    model,opt,lr = init(task,505,factory)
    if hasattr(law,"bind"):
        law.bind(model)
    rng = torch.Generator(device="cuda").manual_seed(44)
    plan = LANGUAGE if task=="lm" else CURRICULUM
    total = sum(m for m,b,t in plan)
    step_count = 0
    times = []
    for updates,b,t in plan:
        step = Step(model,opt,law,amp)
        torch.cuda.reset_peak_memory_stats()
        n = 22 if task=="lm" else 60
        trace = torch.empty(n+10,2,device="cuda")
        for i in range(n+10):
            if i==10:
                torch.cuda.synchronize()
                start = perf_counter()
            lr.fill_(schedule(task, step_count, total))
            if task=="lm":
                xy = torch.randint(8192,(b,t+1),generator=rng,device="cuda")
                x,y = xy[:,:-1], xy[:,1:]
            else:
                x,y = batch("recall",b,t,rng,"cuda")
            trace[i].copy_(step(x,y))
            step_count += 1
        torch.cuda.synchronize()
        sec = perf_counter()-start
        if not torch.isfinite(trace).all() or trace[:,1].min()<=0:
            raise RuntimeError("Invalid pilot trace")
        for param in model.parameters():
            if int(opt.state[param]["step"].item()) != step_count:
                raise RuntimeError("Missing gradient or graph replay")
        times.append(dict(n=t, batch=b, steps=n, seconds=sec, predicted=sec*updates/n,
                          peak_gib=torch.cuda.max_memory_allocated()/2**30))
        del step
    return dict(job=job, parameters=sum(p.numel() for p in model.parameters()), times=times,
                predicted=sum(r["predicted"] for r in times))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups",nargs="+",choices=GROUPS,default=GROUPS)
    p.add_argument("--pilot",action="store_true")
    args = p.parse_args()
    env = configure()
    folder = CACHE/"boundary_models"
    folder.mkdir(exist_ok=True,parents=True)
    RESULTS.mkdir(exist_ok=True,parents=True)
    start = perf_counter()
    work = [job for group in args.groups for job in jobs(group)]
    with training_stream():
        if args.pilot:
            sample = list(dict.fromkeys(proxy(job) for job in work))
            # Verify the largest memory consumers first.
            sample.sort(key=lambda j: (SHAPES.get(j[1],(0,)),j[2].endswith("gain")),reverse=True)
            rows, forecast = [], {}
            for job in sample:
                row = pilot(job)
                rows.append(row)
                forecast[job] = row["predicted"]
                print(job, round(row["predicted"],1), "s/fit", round(max(r["peak_gib"] for r in row["times"]),2),
                      "GiB",flush=True)
                gc.collect()
                torch.cuda.empty_cache()
            groups = {g:sum(forecast[proxy(j)] for j in jobs(g))*len(SEEDS) for g in args.groups}
            print("Projected training seconds",groups,flush=True)
            data = dict(**env,rows=rows,projected_training_seconds=groups)
            (RESULTS/"pilot.json").write_text(json.dumps(data,indent=2)+"\n")
        else:
            env["training_source_sha256"] = signature()
            tokens = lm_data(CACHE/"training_text") if any(j[0]=="lm" for j in work) else None
            for job in work:
                for seed in SEEDS:
                    path = folder/(identifier(job,seed)+".json")
                    if path.exists() and json.loads(path.read_text()).get("training_source_sha256") != signature():
                        raise RuntimeError(f"Incompatible cached protocol at {path}")
                    factory,attention = spec(job)
                    run(job[0],key(job),seed,tokens,folder,env,attention,factory,job[3])
                    gc.collect()
                    torch.cuda.empty_cache()
    print("Elapsed seconds",round(perf_counter()-start,2),flush=True)


if __name__=="__main__":
    main()
