"""Full-prefix experiments, with resumable per-batch outputs."""
import argparse
import csv
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers

if __package__:
    from .model import Attention, ROOT, REVISION, load, forward
    from .design import FIELDS, METRICS, GRID, LENGTHS, SWEEP, COLUMNS
    from .books import sha, HERE
else:
    from model import Attention, ROOT, REVISION, load, forward
    from design import FIELDS, METRICS, GRID, LENGTHS, SWEEP, COLUMNS
    from books import sha, HERE


def verify_books(cache, split):
    with (HERE / "books.csv").open() as f:
        meta = [r for r in csv.DictReader(f) if r["split"] == split]
    with np.load(cache / "scale_books.npz") as a:
        ids, keys = a[split], a[split+"_ids"]
    for row, key, seq in zip(meta, keys, ids, strict=True):
        if (key != row["book_id"] or sha(seq[:-1].tobytes()) != row["prefix_sha256"]
                or sha(seq[-16:].tobytes()) != row["targets_sha256"]):
            raise ValueError(f"PG-19 tokenization mismatch in {key}")
    return ids, keys


def score(outputs, targets):
    lp, h = outputs
    return (-lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1),
            lp.exp(), lp.argmax(-1), h)


def compare(alt, base):
    # Per target. Final hidden-state relative RMS covers the entire prefix.
    a, p, token, h = alt
    b, ref, other, old = base
    relative = (h-old).norm(dim=(1, 2))/old.norm(dim=(1, 2)).clamp_min(1e-12)
    return [a-b, (p-ref).abs().sum(-1)/2, (token==other).double(),
            relative[:, None].expand_as(a)]


def measure(model, seq, modes, hook_type=Attention, run=forward):
    ids, targets = seq[:, :-1], seq[:, -16:]

    def evaluate(mode, kind):
        hook = hook_type(mode, kind, capture=(kind == "exact"))
        output = score(run(model, ids, hook), targets)
        return output, hook

    native, control = evaluate("native", "exact")
    mean, _ = evaluate("norm", "mean")
    values, stats, diag = [], [], []
    grouped = []
    windows = np.array([w or 0 for w in getattr(control, "windows", [])], dtype=int)
    def reduce_rows(err):
        return torch.stack([err.mean((1, 2)), err.amax((1, 2)), err.amin((1, 2))], 1)
    for mode in modes:
        exact, hook = (native, control) if mode == "native" else evaluate(mode, "exact")
        stat = torch.stack(hook.stats, 1)
        err = torch.stack(hook.diag, 1)
        stats.append(stat)
        diag.append(reduce_rows(err))
        if windows.size:
            if mode == "norm" and (err[..., 1] > err[..., 8]+1e-6).any():
                raise ValueError("Taylor TV violated its visible-length bound")
            grouped.append(torch.stack([reduce_rows(err[:, mask.tolist()])
                                        for mask in (windows>0, windows==0)], 1))
        if mode == "native" and len(modes) == 2:
            # Only the normalized Taylor comparison is needed off the sweep.
            linear = None
        else:
            linear, _ = evaluate(mode, "linear")
        fields = [exact[0]] + compare(exact, native) + compare(exact, mean)
        fields.extend(compare(exact, linear) if linear is not None else
                      [torch.full_like(exact[0], float("nan"))]*4)
        values.append(torch.stack(fields, -1))
        del exact, linear
    v, st, di = (torch.stack(x).cpu().numpy() for x in (values, stats, diag))
    linear_count = len(modes) if len(modes) > 2 else 1
    if (not np.isfinite(st).all() or not np.isfinite(di).all() or
            not np.isfinite(v[..., :-4]).all() or not np.isfinite(v[:linear_count, ..., -4:]).all()):
        raise ValueError("Nonfinite model outcome")
    if (di[0, :, 1, 4] > 1.00001).any() or (di[0, :, 1, 1] > di[0, :, 1, 8]+1e-6).any():
        raise ValueError("Normalized score or Taylor TV bound violated")
    extra = {} if not grouped else dict(windows=windows, group_diag=torch.stack(grouped).cpu().numpy())
    return dict(values=v, stats=st, diag=di, **extra,
                native_nll=native[0].cpu().numpy(), mean_nll=mean[0].cpu().numpy())


def capture(model, results, work, n, seq, keys, hook_type=Attention, run=forward):
    modes = GRID if n in SWEEP else ("norm", "native")
    batch = min(4, max(1, 4096//n))
    chunks = []
    for start in range(0, len(seq), batch):
        sl = slice(start, start+batch)
        batch_file = work / f"batch_{n}_{start}.npz"
        if not batch_file.exists():
            torch.cuda.reset_peak_memory_stats()
            tic = perf_counter()
            x = torch.as_tensor(seq[sl, -n-1:], device="cuda", dtype=torch.long)
            measured = measure(model, x, modes, hook_type, run)
            tmp = batch_file.with_suffix(".part.npz")
            np.savez(tmp, modes=modes, books=keys[sl], n=n,
                     seconds=perf_counter()-tic,
                     peak=torch.cuda.max_memory_allocated()/2**30, **measured)
            tmp.replace(batch_file)
        with np.load(batch_file) as f:
            if (int(f["n"]) != n or tuple(f["modes"]) != modes or
                    not np.array_equal(f["books"], keys[sl])):
                raise ValueError("Incompatible partial run, use a fresh work directory")
            chunks.append(dict(f))
        elapsed = sum(float(c["seconds"]) for c in chunks)
        done = start+len(keys[sl])
        print(f"{n}: {done}/{len(keys)} books, {elapsed:.1f}s, "
              f"peak {float(chunks[-1]['peak']):.2f} GiB", flush=True)
    def join(name, axis=1):
        return np.concatenate([c[name] for c in chunks], axis=axis)
    extras, groups = {}, {}
    if "windows" in chunks[0]:
        extras = dict(windows=chunks[0]["windows"], head_dim=model.config.head_dim,
                      global_head_dim=model.config.global_head_dim)
        groups = dict(groups=["local","global"], group_diag=join("group_diag"))
    np.savez_compressed(results/f"rows_{n}.npz", modes=modes, n=n, books=keys, **extras,
                        stats=join("stats"), fields=FIELDS)
    np.savez_compressed(results/f"quality_{n}.npz", modes=modes, n=n, books=keys, **extras, **groups,
                        values=join("values"), columns=COLUMNS,
                        native_nll=join("native_nll", 0), mean_nll=join("mean_nll", 0),
                        diag=join("diag"), metrics=METRICS, reductions=["mean","max","min"])
    return dict(modes=len(modes), books=len(keys), batch_size=batch, seconds=elapsed,
                peak_allocated_gib=max(float(c["peak"]) for c in chunks))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT/"tmp")
    parser.add_argument("--work", type=Path, help="Unique folder for resumable batches")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", choices=LENGTHS, default=LENGTHS)
    args = parser.parse_args()
    work = args.work or args.cache / "scale_work"
    work.mkdir(exist_ok=True, parents=True)
    args.results.mkdir(exist_ok=True, parents=True)
    seq, keys = verify_books(args.cache, "test")
    tic = perf_counter()
    model = load(args.cache)
    info = dict(revision=REVISION, python=platform.python_version(), torch=torch.__version__,
                transformers=transformers.__version__, numpy=np.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), dtype="float32", tf32=False,
                load_and_check_seconds=perf_counter()-tic, lengths={})
    for n in args.lengths:
        info["lengths"][n] = capture(model, args.results, work, n, seq, keys)
        info["elapsed_seconds"] = perf_counter()-tic
        (args.results/"run.json").write_text(json.dumps(info, indent=2)+"\n")
        print("finished", n, info["lengths"][n], "total", info["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    main()
