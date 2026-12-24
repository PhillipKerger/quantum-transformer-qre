"""Matched training. Only final checkpoints are used for evaluation."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from decoder import SEEDS, LM_TRAIN, TASK_TRAIN, CURRICULUM, LANGUAGE
from engine import DEVICE, TMP, HERE, Step, init, schedule, configure, training_stream
from synthetic import batch


def digest(model):
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def lm_data(cache):
    from textdata import verify
    info = verify(cache)
    ids = np.fromfile(cache/"train.bin", dtype="<u2")
    if ids.max() >= 8192 or ids.size != info["splits"]["train"]["tokens"]:
        raise ValueError("Check training stream")
    return torch.from_numpy(ids.astype(np.int32)).to(DEVICE)


def blocks(tokens, seed, updates, b, t):
    # The subset is fixed. Each seed shuffles its order in exactly the same
    # way for all attention variants, without reusing target positions.
    population = (tokens.numel()-1)//t
    count = updates*b
    if count > population:
        raise ValueError("Not enough training tokens")
    picked = np.random.default_rng(43).permutation(population)[:count]
    np.random.default_rng(seed).shuffle(picked)
    index = torch.from_numpy(picked).to(DEVICE).view(updates, b)
    return tokens.unfold(0, t+1, t), index, hashlib.sha256(picked.tobytes()).hexdigest()


def run(task, mode, seed, tokens, folder, env, attention=None, factory=None, amp=True):
    key = f"{task}_{mode}_{seed}"
    path = folder / f"{key}.json"
    checkpoint = folder / f"{key}.pt"
    if path.exists() and checkpoint.exists():
        print("Reusing", key, flush=True)
        return
    language = task == "lm"
    plan = LANGUAGE if language else CURRICULUM
    total = sum(s for s, b, t in plan)
    model, opt, lr = init(task, seed) if factory is None else init(task, seed, factory)
    record = dict(**env, task=task, mode=mode, seed=seed,
                  parameters=sum(p.numel() for p in model.parameters()),
                  init_sha256=digest(model), plan=plan, history=[])
    if factory is not None:
        if hasattr(attention, "bind"):
            attention.bind(model)
        record["amp"] = amp
        h = hashlib.sha256()
        for name, p in model.named_parameters():
            if name != "log_gain":
                h.update(p.detach().cpu().numpy().tobytes())
        record["base_sha256"] = h.hexdigest()
    if language:
        windows, order, record["order_sha256"] = blocks(tokens, seed, *plan[0])
    else:
        rng = torch.Generator(device=DEVICE).manual_seed(10000+seed)
    trace = torch.empty((total, 2), device=DEVICE)
    it, num_tokens, reported = 0, 0, 0
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = perf_counter()
    print("Start", key, flush=True)
    for updates, b, t in plan:
        step = Step(model, opt, mode if attention is None else attention, amp=amp)
        for j in range(updates):
            if language:
                z = windows[order[it]].long()
                x, y = z[:, :-1], z[:, 1:]
            else:
                source = "recall" if task in ("paired", "aligned") else task
                x, y = batch(source, b, t, rng, DEVICE)
            rate = schedule(task, it, total)
            lr.fill_(rate)
            trace[it].copy_(step(x, y))
            it += 1
            num_tokens += b*t
            if it % (512 if language else 128) == 0 or j == updates-1:
                h = trace[reported:it].cpu().numpy().astype(float)
                elapsed = perf_counter()-start
                if not np.isfinite(h).all():
                    raise ArithmeticError(f"Nonfinite loss or norm at {key} step {it}")
                record["history"].append(dict(step=it, n=t, tokens=num_tokens,
                    lr=rate, loss=h[:,0].mean(), grad_norm=h[:,1].mean(),
                    max_grad_norm=h[:,1].max(), seconds=elapsed))
                reported = it
                if language or it == total:
                    print(key, it, "loss", round(h[:,0].mean(), 5),
                          round(elapsed, 2), "s", flush=True)
        del step
    if int(opt.state[model.token.weight]["step"].item()) != total:
        raise RuntimeError("Incorrect number of optimizer steps")
    record.update(steps=it, tokens=num_tokens, train_seconds=elapsed,
                  peak_gib=torch.cuda.max_memory_allocated()/2**30,
                  final_sha256=digest(model))
    if record["init_sha256"] == record["final_sha256"]:
        raise RuntimeError("Weights did not change")
    state = {k: p.detach().cpu() for k, p in model.state_dict().items()}
    if not all(torch.isfinite(v).all() for v in state.values()):
        raise FloatingPointError("Nonfinite checkpoint")
    part = checkpoint.with_suffix(".part")
    torch.save(state, part)
    part.replace(checkpoint)
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps(record, indent=2)+"\n")
    part.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=TMP/"trained")
    p.add_argument("--cache", type=Path, default=TMP/"training_text")
    tasks = ["recall", "paired", "count", "lm", "aligned"]
    p.add_argument("--tasks", nargs="+", default=tasks, choices=tasks)
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    env = configure()
    with training_stream():
        for task in args.tasks:
            modes = LM_TRAIN if task == "lm" else TASK_TRAIN
            tokens = lm_data(args.cache) if task == "lm" else None
            for seed in SEEDS:
                for mode in modes:
                    run(task, mode, seed, tokens, args.folder, env)
                    gc.collect()
                    torch.cuda.empty_cache()
    print("Finished", args.tasks, round(perf_counter()-start, 1), "s", flush=True)


if __name__ == "__main__":
    main()
