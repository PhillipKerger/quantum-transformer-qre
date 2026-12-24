"""Resumable final-row experiment for the six trained FF and SS checkpoints."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from corpus import ROOT, WORK, LENGTHS, MAX, corpus, digest
from model import (HEADS, DIM, LAWS, SEEDS, Layer, checkpoint, positions,
                   input_scale, weight_scale, training_ratio)
from kernels import cauchy, diagnostics, exact, max_key_norm, moments, sample, taylor

HERE = Path(__file__).resolve().parent
BUDGETS = (64, 435, 4096, 15625)
REPEATS = 16
BATCH = 4
TRIALS = 5
ENVELOPES = ("unit", "tight")


def seed_for(*items):
    # Case-specific seeds make retries and resumed runs independent of loop order.
    return int(digest(json.dumps(items).encode())[:15], 16)


def timed(stages, seed, device):
    """Synchronized wall times and incremental allocated GPU peaks. One query."""
    times = np.empty((len(stages), TRIALS))
    peaks = np.zeros_like(times, dtype=np.int64)
    padded = np.zeros_like(peaks)
    rng = random.Random(seed)
    order = list(range(len(stages)))
    names = list(stages)
    for trial in range(-1, TRIALS):
        rng.shuffle(order)
        for i in order:
            fn = stages[names[i]]
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
            start = time.perf_counter()
            out = fn()
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if trial >= 0:
                times[i, trial] = elapsed
                if device.type == "cuda":
                    peaks[i, trial] = torch.cuda.max_memory_allocated() - base
                if names[i].startswith("sample_"):
                    padded[i, trial] = out[2]
            del out
    return dict(stages=names, seconds=times, peak_bytes=peaks, timed_padded=padded)


def evaluate(layer, ids, law, key, budgets=BUDGETS, repeats=REPEATS, batch=BATCH):
    """One (checkpoint, book, prefix length) with every head evaluated."""
    n = ids.numel()
    device = ids.device
    x = layer.hidden(ids)
    w = layer.weight
    q = layer.query(x)
    k, v = layer.kv(x)
    sx, sw = input_scale(x, law), weight_scale(w, law)
    scale = (sx * sw).reciprocal()
    max_k = max_key_norm(k)
    bounds = [torch.ones_like(scale), cauchy(q, max_k, scale)]
    stats = moments(k, v)
    y, audit = diagnostics(q, k, v, scale, bounds[1], stats)
    audit["training_ratio"] = training_ratio(x, w, law, sx, sw)
    audit["input_norm2"] = sx.expand_as(sw)
    audit["weight_norm2"] = sw

    # Query timings have the appropriate caches already on device. Cold
    # construction passes and the common norm work are measured separately.
    sum_v = stats[1]
    stages = dict(
        hidden=lambda: layer.hidden(ids),
        project_kv=lambda: layer.kv(x),
        project_q=lambda: layer.query(x),
        input_norm=lambda: input_scale(x, law),
        weight_norm=lambda: weight_scale(w, law),
        scale=lambda: (sx * sw).reciprocal(),
        max_key_norm=lambda: max_key_norm(k),
        build_mean=lambda: v.sum(dim=1),
        build_taylor=lambda: moments(k, v),
        exact=lambda: exact(q, k, v, scale),
        mean=lambda: sum_v / n,
        taylor=lambda: taylor(q, stats, scale, n),
    )
    errors, counts, pads = [], [], []
    if repeats % batch:
        raise ValueError("Replicate count must be divisible by batch size")
    for label, bound in zip(ENVELOPES, bounds):
        gen = torch.Generator(device=device).manual_seed(seed_for(key, label, "accuracy"))
        err, stops, chunks = [], [], []
        for _ in range(repeats // batch):
            estimates, used, size = sample(q, k, v, scale, bound, budgets, batch, gen)
            err.append((estimates - y[:, None, None, :]).square().sum(-1))
            stops.append(used)
            chunks.append(size)
        errors.append(torch.cat(err, dim=1))
        counts.append(torch.cat(stops, dim=1))
        pads.append(chunks)
        for m in budgets:
            g = torch.Generator(device=device).manual_seed(seed_for(key, label, "timing", m))

            def query(m=m, label=label, g=g):
                b = torch.ones_like(scale) if label == "unit" else cauchy(q, max_k, scale)
                return sample(q, k, v, scale, b, (m,), 1, g)

            stages[f"sample_{label}_{m}"] = query

    results = dict(metrics=list(audit), rows=torch.stack(list(audit.values()), -1).cpu().numpy(),
                   squared_error=torch.stack(errors).cpu().numpy(),
                   proposals=torch.stack(counts).int().cpu().numpy(),
                   padded=np.asarray(pads, dtype=np.int32))
    results.update(timed(stages, seed_for(key, "order"), device))
    for name, array in results.items():
        if isinstance(array, np.ndarray) and not np.isfinite(array).all():
            raise FloatingPointError(f"{key} nonfinite {name}")
    return results


def assemble(folder, meta, manifest, cases):
    folder.mkdir(parents=True, exist_ok=True)
    stacks = {}
    for path in cases:
        with np.load(path, allow_pickle=False) as f:
            for name in f.files:
                if name in ("metrics", "stages"):
                    if f[name].tolist() != meta.setdefault(name, f[name].tolist()):
                        raise ValueError("Incompatible cached results")
                else:
                    stacks.setdefault(name, []).append(f[name])
    temp = folder / ".results.npz"
    np.savez_compressed(temp, **{k: np.stack(v) for k, v in stacks.items()})
    temp.replace(folder / "results.npz")
    with (folder / "books.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(manifest[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(manifest)
    (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


@torch.inference_mode()
def run(pilot):
    start = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(5090)
    device = torch.device("cuda")
    manifest, windows = corpus()
    if len(windows) != 10 or len(manifest) != 32:
        raise ValueError("Expected exactly ten eligible test books")
    books = list(windows)[:1] if pilot else list(windows)
    seeds = SEEDS[:1] if pilot else SEEDS
    sources = [HERE / f for f in ("study.py", "kernels.py", "corpus.py", "model.py")]
    sources.extend([ROOT / "training_5090" / "decoder.py", ROOT / "tight_5090" / "norms.py"])
    meta = dict(
        sources={p.name: digest(p.read_bytes().replace(b"\r\n", b"\n")) for p in sources},
        device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
        heads=HEADS, head_dim=DIM, lengths=LENGTHS, budgets=BUDGETS, repeats=REPEATS,
        batch=BATCH, trials=TRIALS, envelopes=ENVELOPES,
    )
    fingerprint = digest(json.dumps([meta, manifest], sort_keys=True).encode())[:20]
    saved = WORK / fingerprint
    saved.mkdir(exist_ok=True)
    pos = positions(MAX)
    gpu_pos = pos.to(device)
    cases, paths, hashes = [], [], {}
    todo = len(LAWS) * len(seeds) * len(books) * len(LENGTHS)
    for law, seed in itertools.product(LAWS, seeds):
        model, checksum = checkpoint(law, seed)
        hashes[f"{law}_{seed}"] = checksum
        torch.testing.assert_close(pos[:1024], model.pos)
        layer = Layer(model, gpu_pos)
        for book in books:
            ids = torch.as_tensor(windows[book].astype(np.int64), device=device)
            for n in LENGTHS:
                key = (law, seed, book, n)
                path = saved / f"{checksum}_{book}_{n}.npz"
                cases.append(key)
                paths.append(path)
                if path.exists():
                    continue
                t = time.perf_counter()
                data = evaluate(layer, ids[-n:], law, key)
                temp = path.with_suffix(".part.npz")
                np.savez(temp, **data)
                temp.replace(path)
                print(f"{len(paths)}/{todo} {key} {time.perf_counter()-t:.3f}s", flush=True)
        del layer, model
    meta.update(pilot=pilot, weights=hashes, cases=cases)
    folder = WORK / "pilot" if pilot else HERE / "results"
    assemble(folder, meta, manifest, paths)
    print(f"{len(cases)} completed in {time.perf_counter()-start:.2f}s. Results in {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Longest eligible book, first seed")
    run(parser.parse_args().pilot)
