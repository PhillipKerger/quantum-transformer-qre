"""Validation pilot, full frozen PG-19 sweep and cache benchmark on one GPU."""
import argparse
import csv
import json
from pathlib import Path
import platform
import random
import shutil
from time import perf_counter

import numpy as np
import torch
import transformers

from inputs import CACHE, LENGTHS, MODEL, REVISION, get_books, sha
from model import Attention, load, forward, native_parity
from reference import Dense
from report import summarize, plot
from qwen_5090.scale.capture import capture, measure
from qwen_5090.scale.benchmark import STEPS, KINDS, timed, tv
from qwen_5090.scale.design import SWEEP, GRID


def gpu(ids):
    return torch.as_tensor(ids, dtype=torch.long, device="cuda")


def validate(model, docs):
    parity = [native_parity(model, gpu(docs(n)[:1, :-1])) for n in (256,2048)]
    comparison = []
    for kind in KINDS:
        ids = gpu(docs(256)[:, :-1])
        ref = forward(model, ids, Dense("norm",kind))[0]
        out = forward(model, ids, Attention("norm",kind))[0]
        err = tv(ref,out)
        if not err.max().item() < .001:
            raise ArithmeticError(f"FP64 row check for {kind} failed")
        comparison.append(dict(kind=kind, n=256, mean_tv=err.mean().item(),
                               max_tv=err.max().item(), targets=err.numel()))
    return dict(native_parity=parity, explicit_fp64=comparison)


def benchmark(model, docs, results, lengths=LENGTHS, trials=3):
    rng = random.Random(20261223)
    for kind in KINDS:
        timed(model, gpu(docs(256)[:1,:-1]), kind, Attention, forward)
    rows = []
    for n in lengths:
        ids = gpu(docs(n)[:1,:-1])
        refs = {k:forward(model, ids, Attention("norm",k), count=STEPS+1)[0] for k in KINDS}
        for trial in range(trials):
            for kind in rng.sample(KINDS,len(KINDS)):
                row, lp = timed(model, ids, kind, Attention, forward)
                gap = tv(lp,refs[kind])
                if not gap.max().item() < .001:
                    raise ArithmeticError(f"Cache discrepancy for {n} {kind}")
                row.update(trial=trial, max_tv=gap.max().item(), mean_tv=gap.mean().item())
                rows.append(row)
    with (results/"benchmark.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pilot(model, docs, quantities):
    # Repeat validation examples to time exactly the same batch shapes.
    rows = []
    for n, count in quantities.items():
        b = min(4, max(1,4096//n))
        val = docs(n)
        sample = gpu(val[np.arange(b)%len(val)])
        modes = GRID if n in SWEEP else ("norm","native")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = perf_counter()
        measure(model, sample, modes, Attention, forward)
        torch.cuda.synchronize()
        seconds = perf_counter()-t
        rows.append(dict(n=n, batch=b, books=count, modes=len(modes), seconds=seconds,
                         peak_gib=torch.cuda.max_memory_allocated()/2**30,
                         expected_seconds=seconds*((count+b-1)//b)))
        print(rows[-1],flush=True)
    duration = sum(r["expected_seconds"] for r in rows)
    print("Projected test sweep", round(duration/60,1), "minutes", flush=True)
    return dict(rows=rows, estimated_test_seconds=duration)


def save(path, data):
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(data,indent=2)+"\n")
    temp.replace(path)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--model", type=Path)
    p.add_argument("--work", type=Path)
    p.add_argument("--results", type=Path, default=Path(__file__).resolve().parent/"results")
    p.add_argument("--pilot", action="store_true", help="Stop after validation and timing")
    p.add_argument("--time-first", action="store_true", help="Time validation batches before the full sweep")
    p.add_argument("--lengths", choices=LENGTHS, type=int, nargs="+", default=LENGTHS)
    args = p.parse_args()
    results = args.results
    results.mkdir(exist_ok=True, parents=True)
    anchor = args.cache/"gemma_anchors.csv"
    identity = sha(anchor.read_bytes())
    work = (args.work or args.cache/"gemma_work") / REVISION / identity
    work.mkdir(exist_ok=True, parents=True)
    data = {n:get_books(args.cache,"test",n) for n in sorted(set(args.lengths))}
    val = {n:get_books(args.cache,"validation",n)[0] for n in set(data)|{256,2048}}
    t = perf_counter()
    model = load(args.cache, args.model)
    env = dict(checkpoint=MODEL, revision=REVISION, anchors_sha256=identity,
               gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
               python=platform.python_version(), transformers=transformers.__version__,
               numpy=np.__version__, dtype="float32", tf32=False,
               layers=model.config.num_hidden_layers, heads=model.config.num_attention_heads,
               kv_heads=model.config.num_key_value_heads, width=model.config.head_dim,
               global_width=model.config.global_head_dim, shared_layers=model.config.num_kv_shared_layers,
               lookup_rows=model.model.embed_tokens_per_layer.num_embeddings,
               window=model.config.sliding_window, load_and_check_seconds=perf_counter()-t)
    print(env, flush=True)
    checks = validate(model,val.__getitem__)
    save(results/"validation.json", dict(**env, **checks))
    print("Validation passed", checks, flush=True)
    if args.pilot or args.time_first:
        timing = pilot(model,val.__getitem__,{n:len(v[0]) for n,v in data.items()})
        save(results/"pilot.json",dict(**env, **timing))
    if args.pilot:
        return
    info = dict(**env, lengths={}, preamble_seconds=perf_counter()-t)
    shutil.copyfile(anchor,results/"anchors.csv")
    start = perf_counter()
    benchmark(model,val.__getitem__,results,tuple(data))
    info["benchmark_seconds"] = perf_counter()-start
    for n,(seq,keys) in data.items():
        info["lengths"][n] = capture(model,results,work,n,seq,keys,Attention,forward)
        info["elapsed_seconds"] = perf_counter()-t
        save(results/"run.json", info)
    records, diagnostics = summarize(results, list(data))
    plot(results, records, diagnostics)


if __name__ == "__main__":
    main()
