"""Pilot on validation or run all PG-19 test rollouts, checkpointed by batch."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers

from .decode import METRICS, backend, load, rollout
from .prompts import CACHE, FAMILIES, HASHES, LENGTHS, N_PROMPTS, read

SEED = 914730
CAPACITY = 1024
WORK = CACHE / "rollout_work"


def uniforms(family, split, n, batch_start, b, steps):
    # Independent streams by prompt, stable across resumes and batch sizes.
    def stream(i):
        key = [SEED, FAMILIES.index(family), int(split == "test"), n, i]
        return np.random.default_rng(key).random(steps)
    return np.stack([stream(i) for i in range(batch_start, batch_start+b)], axis=1)


def validate(records, distinct, steps, b):
    if (records.shape != (steps, 2, b, len(METRICS)) or distinct.shape != (3, b)
            or not np.isfinite(records).all() or not np.isfinite(distinct).all()
            or distinct.min() < 1 or distinct.max() > steps):
        raise ValueError("Invalid batch results")
    agree, tv, kl, accept, top1, ratio = np.moveaxis(records, -1, 0)
    if (not np.isin(agree, (0, 1)).all() or not np.isin(top1, (0, 1)).all()
            or not np.array_equal(agree[0], top1[0]) or tv.min() < 0 or tv.max() > 1+1e-12
            or not np.array_equal(accept, np.minimum(ratio, 0))
            or np.any(kl < 2*tv**2 - 1e-11)):
        raise ValueError("Invalid per-step diagnostics")


def save(path, meta, records, distinct, timing, checks):
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, meta=json.dumps(meta), records=records, distinct=distinct,
                        timing=json.dumps(timing), checks=json.dumps(checks))
    tmp.replace(path)


def restore(path):
    with np.load(path, allow_pickle=False) as f:
        meta, timing, checks = (json.loads(f[k].item()) for k in ("meta", "timing", "checks"))
        records, distinct = f["records"], f["distinct"]
    validate(records, distinct, meta["steps"], meta["batch"])
    return meta, records, distinct, timing, checks


def run(args):
    family, split = args.family, ("validation" if args.pilot else "test")
    steps = args.steps or (64 if args.pilot else CAPACITY)
    batch = args.batch
    if (not 10 <= steps <= CAPACITY or not 1 <= batch <= 8
            or N_PROMPTS[split] % batch or not 1 <= args.microbatch <= batch):
        raise ValueError("Check horizon, batch size and microbatch")
    start = perf_counter()
    inputs = read(args.cache, family, split)
    api, hf = backend(family)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the checkpoint study")
    model = load(api, family, args.cache)
    torch.cuda.empty_cache()
    if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
        raise ValueError("TF32 must be disabled")
    print(f"{family} loaded in {perf_counter()-start:.2f}s", flush=True)
    code = sha256()
    for name in ("cache", "decode", "run"):
        code.update(Path(__file__).with_name(name+".py").read_text(encoding="utf8").encode())
    base = dict(family=family, split=split, steps=steps, capacity=CAPACITY,
                revision=api.REVISION, prompts=HASHES[f"{family}_{split}"],
                graph=not args.no_graph, batch=batch, microbatch=args.microbatch,
                seed=SEED, torch=torch.__version__, transformers=transformers.__version__,
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), code=code.hexdigest())
    out = args.work / split / family
    out.mkdir(parents=True, exist_ok=True)
    estimate = 0
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for n in args.lengths:
            projected = []
            for idx in range(0, len(inputs), batch):
                path = out / f"n{n:04}_batch{idx:02}.npz"
                meta = dict(base, n=n, start=idx)
                if path.exists() and not args.pilot:
                    previous, _, _, timing, checks = restore(path)
                    if previous != meta or bool(checks) != (idx == 0):
                        raise ValueError(f"Incompatible checkpoint {path}, choose another work directory")
                    print("Verified", path.name, flush=True)
                else:
                    prompts = torch.as_tensor(inputs[idx:idx+batch, -n:], dtype=torch.long,
                                              device="cuda")
                    u = torch.as_tensor(uniforms(family, split, n, idx, batch, steps), device="cuda")
                    torch.cuda.reset_peak_memory_stats()
                    records, distinct, timing, checks = rollout(
                        model, api, hf, prompts, u, CAPACITY, args.microbatch,
                        graph=base["graph"], verify=(idx == 0))
                    validate(records, distinct, steps, batch)
                    save(path, meta, records, distinct, timing, checks)
                    print(f"{family} {split} n={n} [{idx},{idx+batch})",
                          json.dumps(timing), "max parity TV",
                          max((c["max_tv"] for c in checks), default=None), flush=True)
                duration = timing["prefill_s"] + timing["warmup_s"]
                duration += (CAPACITY-3) * timing["decode_s"] / timing["timed_steps"]
                projected.append(duration)
            seconds = N_PROMPTS["test"] / batch * float(np.mean(projected))
            estimate += seconds
            print(f"{family} n={n} projected {CAPACITY}-step test time {seconds/60:.2f} min",
                  flush=True)
    print(f"{family} projected total {estimate/60:.2f} min excluding startup and parity checks",
          f"elapsed {perf_counter()-start:.2f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--pilot", action="store_true", help="Validation only, 64 steps by default")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--microbatch", type=int, default=1, help="Prefill microbatch")
    parser.add_argument("--lengths", type=int, nargs="+", default=LENGTHS, choices=LENGTHS)
    parser.add_argument("--steps", type=int, help="Override generation horizon up to 1024")
    parser.add_argument("--no-graph", action="store_true", help="Eager diagnostic fallback")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--work", type=Path, default=WORK)
    run(parser.parse_args())
