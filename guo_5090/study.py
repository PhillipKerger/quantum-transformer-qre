"""Matched GPU training and frozen evaluation for the Guo scaling grid."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent/"training_5090")]
from guo_5090.audit import audit, predict
from guo_5090.block import LAWS, Network
from guo_5090.plan import (LENGTH, N_AUDIT, N_TEST, PLAN, TASKS, TRAIN, WIDTHS,
                           design, key)
from engine import Step, configure, init, schedule, training_stream
from synthetic import batch
from train import digest


def source_digest():
    h = hashlib.sha256()
    for folder, paths in [(HERE, ("plan.py", "block.py", "audit.py", "study.py")),
                          (HERE.parent/"training_5090", ("synthetic.py", "engine.py", "train.py"))]:
        for p in paths:
            h.update((folder/p).read_text().encode())
    return h.hexdigest()


def save_json(path, obj):
    part = path.with_suffix(".part")
    part.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")
    part.replace(path)


def elapsed(t):
    torch.cuda.synchronize()
    return perf_counter()-t


def train(task, model, opt, rate, seed, law, pilot=False):
    start = perf_counter()
    generator = torch.Generator(device="cuda").manual_seed(10000+seed)
    total = sum(s for s, _, _ in PLAN)
    trace = torch.empty(total, 2, device="cuda")
    stages = []
    history = []
    it = 0
    for steps, b, n in PLAN:
        step = Step(model, opt, law, amp=False)
        count = 48 if pilot else steps
        stage_start = perf_counter()
        last = it
        for j in range(count):
            if j == 8:
                overhead = elapsed(stage_start)
                timed = perf_counter()
            rate.fill_(schedule(task, it, total))
            x, y = batch(task, b, n, generator, "cuda")
            trace[it].copy_(step(x, y))
            it += 1
            if it-last == 128 or j == count-1:
                vals = trace[last:it].cpu().numpy().astype(float)
                if not np.isfinite(vals).all():
                    raise FloatingPointError(f"Nonfinite loss or gradient at step {it}")
                history.append(dict(step=it, n=n, loss=vals[:, 0].mean(),
                                    grad_norm=vals[:, 1].mean(), max_norm=vals[:, 1].max()))
                last = it
        seconds = elapsed(timed)
        stages.append(dict(length=n, batch=b, updates=count, warmup_seconds=overhead,
                           seconds=seconds, timed_updates=count-8,
                           projected_seconds=overhead+seconds*(steps-8)/(count-8)))
        del step
    if {int(state["step"].item()) for state in opt.state.values()} != {it}:
        raise RuntimeError("Incorrect optimizer step count")
    if len(opt.state) != len(list(model.parameters())):
        raise RuntimeError("One or more parameters unused")
    return dict(stages=stages, history=history, steps=it, train_seconds=elapsed(start),
                projected_train_seconds=sum(r["projected_seconds"] for r in stages))


def run(task, d, depth, seed, law, env, results, checkpoints, pilot=False):
    name = key(task, d, depth, seed, law)
    if not pilot:
        path = results/(name+".json")
        scores = results/(name+".npz")
        if path.exists() and scores.exists():
            previous = json.loads(path.read_text())
            if previous["source_sha256"] != env["source_sha256"]:
                raise ValueError("Source changed since the last run. Use a new output directory.")
            if previous["scores_sha256"] != hashlib.sha256(scores.read_bytes()).hexdigest():
                raise ValueError("Score archive changed")
            print("Reusing", name, flush=True)
            return previous
    print("Pilot" if pilot else "Start", name, flush=True)
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    model, opt, rate = init(task, seed, lambda t: Network(t, d, depth))
    record = dict(**env, task=task, width=d, depth=depth, seed=seed, law=law,
                  parameters=sum(p.numel() for p in model.parameters()),
                  init_sha256=digest(model), plan=PLAN)
    # Use the original training_5090 evaluation stream for held-out comparisons.
    test_seed = (96000 if pilot else 86000) + LENGTH + (2048 if task == "count" else 0)
    generator = torch.Generator(device="cuda").manual_seed(test_seed)
    ids, labels = batch(task, N_TEST, LENGTH, generator, "cuda")
    record.update(test_seed=test_seed, test_sha256=hashlib.sha256(
        ids.cpu().numpy().tobytes()+labels.cpu().numpy().tobytes()).hexdigest())
    # Independent instance to keep training at FP32 and the optimizer intact.
    initial = Network(task, d, depth)
    initial.load_state_dict(model.state_dict())
    columns, init_stats, init_logits = audit(initial.to("cuda", torch.float64), ids[:N_AUDIT])
    del initial
    record.update(train(task, model, opt, rate, seed, law, pilot))
    record["final_sha256"] = digest(model)
    if record["init_sha256"] == record["final_sha256"]:
        raise ArithmeticError("Unchanged model")
    del opt
    model.eval()
    state = {k: p.detach().cpu() for k, p in model.state_dict().items()}
    if not all(torch.isfinite(p).all() for p in state.values()):
        raise ArithmeticError("Invalid weights")
    if not pilot:
        part = checkpoints/(name+".part")
        torch.save(state, part)
        part.replace(checkpoints/(name+".pt"))
    logits = predict(model, ids)
    names, stats, audit_logits = audit(model.double(), ids[:N_AUDIT])
    if not np.array_equal(names, columns):
        raise RuntimeError("Mismatched diagnostics")
    if not pilot:
        with scores.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f, laws=LAWS, labels=labels.cpu().numpy().astype(np.uint8),
                                logits=logits, columns=columns, stats=stats, audit_logits=audit_logits,
                                init_stats=init_stats, init_logits=init_logits)
        scores.with_suffix(".part").replace(scores)
        record["scores_sha256"] = hashlib.sha256(scores.read_bytes()).hexdigest()
    record.update(seconds=elapsed(start), peak_gib=torch.cuda.max_memory_allocated()/2**30)
    record["projected_seconds"] = (record["seconds"]-record["train_seconds"]
                                   + record["projected_train_seconds"])
    print(name, "loss", round(record["history"][-1]["loss"], 5),
          "seconds", round(record["seconds"], 2), "peak GiB", round(record["peak_gib"], 2),
          "projected seconds", round(record["projected_seconds"], 1), flush=True)
    if not pilot:
        save_json(path, record)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--results", type=Path, default=HERE/"results")
    p.add_argument("--checkpoints", type=Path, default=HERE.parent/"tmp"/"guo_5090")
    args = p.parse_args()
    args.results.mkdir(exist_ok=True, parents=True)
    if not args.pilot:
        args.checkpoints.mkdir(parents=True, exist_ok=True)
    env = dict(**configure(), source_sha256=source_digest())
    print(env, flush=True)
    if args.pilot:
        # Depths 10 and 11 bracket the grid mean of 10.5. Also test peak memory.
        jobs = [(task, d, 10+i, 8301, law) for d in WIDTHS
                for i, task in enumerate(TASKS) for law in TRAIN]
        jobs.append(("recall", 256, 32, 8301, "guo"))
    else:
        jobs = list(design())
    start = perf_counter()
    rows = []
    with training_stream():
        for job in jobs:
            rows.append(run(*job, env, args.results, args.checkpoints, args.pilot))
            gc.collect()
            torch.cuda.empty_cache()
    if args.pilot:
        estimate = sum(row["projected_seconds"] for row in rows[:-1]) * len(list(design()))/(len(rows)-1)
        save_json(args.results/"pilot.json", dict(rows=rows, projected_seconds=estimate,
                                                  runs=len(list(design()))))
        print("Estimated grid hours", round(estimate/3600, 3), flush=True)
    print("Total elapsed seconds", round(perf_counter()-start, 2), flush=True)


if __name__ == "__main__":
    main()
