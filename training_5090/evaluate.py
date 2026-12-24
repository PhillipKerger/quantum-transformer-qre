"""Freeze each checkpoint, swap attention only, and score common held-out inputs."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from decoder import Decoder, EVALUATE, LM_TRAIN, TASK_TRAIN, SEEDS, scales
from engine import DEVICE, HERE, TMP, configure
from synthetic import LENGTHS, batch
from train import digest

SAMPLES = 2048
LABELS = ("loss", "correct", "tv_trained", "match_trained", "tv_guo", "match_guo")
DIAGS = ("rms_input", "alpha_s", "alpha_w", "score_l2", "pmax", "entropy",
         "row_tv_uniform", "denominator", "alpha_ff")
CHECKS = ("max_abs_logit_gap", "mean_tv_fp32_fp64", "max_tv_fp32_fp64",
          "mean_tv_guo_fp64", "max_tv_guo_fp64")


def lm_windows(cache, device=DEVICE):
    """Score every test target once. Use EOS to start an article, never cross articles."""
    from textdata import verify
    meta = verify(cache)["splits"]["test"]
    ids = np.fromfile(cache/"test.bin", dtype="<u2").astype(np.int64)
    starts = meta["starts"]+[len(ids)]
    doc, examples, sizes = [], [], []
    for i, (lo, hi) in enumerate(zip(starts[:-1], starts[1:], strict=True)):
        if ids[hi-1] != 0:
            raise ValueError("Expected an EOS boundary")
        article = np.concatenate(([0], ids[lo:hi]))
        for j in range(0, hi-lo, 256):
            y = article[j:j+257]
            examples.append(np.pad(y, (0, 257-len(y))))
            doc.append(i)
            sizes.append(len(y)-1)
    # Put full windows first so probes never include right padding.
    order = np.argsort(-np.asarray(sizes), kind="stable")
    doc, sizes = np.asarray(doc)[order], np.asarray(sizes)[order]
    z = torch.as_tensor(np.stack(examples)[order], device=device)
    mask = torch.arange(256, device=device)[None] < torch.as_tensor(sizes, device=device)[:, None]
    assert sum(sizes) == meta["tokens"]
    return z[:, :-1], z[:, 1:], mask, np.array(doc), np.array(sizes)


def synth(task, n):
    source = "recall" if task in ("paired", "aligned") else task
    rng = torch.Generator(device=DEVICE).manual_seed(86000+n+(2048 if source=="count" else 0))
    x, y = batch(source, SAMPLES, n, rng, DEVICE)
    return x, y, None, np.arange(SAMPLES), np.ones(SAMPLES, dtype=int)


class Diagnostics:
    """One fixed full-length held-out batch, final visible query, all heads and layers."""
    def __init__(self):
        self.layers = []

    def __call__(self, block, mode, u, q, k, v):
        b, h, n, d = q.shape
        w = block.qkv.weight
        aw = w.view(3, h, -1).norm(dim=2).amax(0)[None].expand(b, h)
        ax = u.norm(dim=(1, 2))[:, None].expand(b, h)
        ff = torch.maximum(block.up.weight.norm(), block.down.weight.norm()).expand(b, h)
        dot = (q[:, :, -1:] @ k.transpose(-2, -1)).squeeze(-2)
        if mode in ("standard", "mean"):
            den = torch.full_like(aw, math.sqrt(d) if mode == "standard" else 0.)
            z = dot / math.sqrt(d) if mode == "standard" else torch.zeros_like(dot)
        else:
            scale = scales(mode, u, w, q, k)[:, :, -1]
            den = scale.squeeze(-1).reciprocal()
            z = dot*scale
        if mode == "taylor":
            p = (1+z)/(1+z).sum(-1, keepdim=True)
        else:
            p = z.softmax(-1)
        self.layers.append(torch.stack((
            ax / math.sqrt(n*u.size(-1)), ax, aw, z.norm(dim=-1), p.amax(-1),
            -torch.special.xlogy(p, p).sum(-1), (p-1/n).abs().sum(-1)*.5, den, ff
        ), dim=-1).mean(0))


def numerical(model, ids):
    """Direct dense double-precision re-evaluation on exactly the same inputs."""
    from reference import dense
    guo = dense(model, ids, "guo").softmax(-1)
    checks = []
    for mode in EVALUATE:
        ref = dense(model, ids, mode)
        val = model(ids, mode).double()
        p = ref.softmax(-1)
        diff = (p-val.softmax(-1)).abs().sum(-1)/2
        tv = (p-guo).abs().sum(-1)/2
        checks.append(torch.stack(((ref-val).abs().max(), diff.mean(), diff.max(), tv.mean(), tv.max())))
    return torch.stack(checks).cpu().numpy()


def metric(logits, y, mask, p, top, ref, arg, guo, best):
    loss = -logits.log_softmax(-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
    def tv(other):
        return (p-other).abs().sum(-1, dtype=torch.float64)/2
    out = torch.stack((loss, top==y, tv(ref), top==arg, tv(guo), top==best), dim=-1)
    return (out * mask.unsqueeze(-1)).sum(1) if mask is not None else out


def evaluate(model, train_mode, task, n, data):
    x, y, mask, doc, sizes = data
    b = 16 if task == "lm" else min(256, 65536//n)
    measures, diags = [], []
    for i in range(0, len(y), b):
        sl = slice(i, i+b)
        obs = []
        for mode in EVALUATE:
            diag = Diagnostics() if i == 0 else None
            obs.append(model(x[sl], mode, diag))
            if diag is not None:
                diags.append(torch.stack(diag.layers))
        native = obs[EVALUATE.index(train_mode)]
        guo = obs[EVALUATE.index("guo")]
        ref, arg = native.softmax(-1), native.argmax(-1)
        p0, a0 = guo.softmax(-1), guo.argmax(-1)
        scores = [metric(out, y[sl], None if mask is None else mask[sl], out.softmax(-1),
                         out.argmax(-1), ref, arg, p0, a0) for out in obs]
        measures.append(torch.stack(scores))
    values = torch.cat(measures, dim=1).cpu().numpy()
    diagnostics = torch.stack(diags).cpu().numpy()
    if not np.isfinite(values).all() or not np.isfinite(diagnostics).all():
        raise FloatingPointError("Nonfinite evaluation")
    if (values[EVALUATE.index(train_mode), :, 2] != 0).any():
        raise RuntimeError("Self comparison not zero")
    return values, diagnostics, doc, sizes


@torch.inference_mode()
def evaluate_run(folder, results, key, dataset):
    log = json.loads((folder/f"{key}.json").read_text())
    task, mode = log["task"], log["mode"]
    path = results / f"{key}.npz"
    if path.exists():
        with np.load(path) as archive:
            if json.loads(str(archive["run"])) != log:
                raise RuntimeError("Re-evaluate in a fresh directory for new checkpoints")
        print("Reusing", key, flush=True)
        return
    tic = perf_counter()
    model = Decoder("paired" if task == "aligned" else task)
    model.load_state_dict(torch.load(folder/f"{key}.pt", map_location="cpu", weights_only=True))
    if digest(model) != log["final_sha256"]:
        raise ValueError("Checkpoint mismatch")
    model.eval().to(DEVICE)
    out = dict(run=json.dumps(log), modes=EVALUATE, fields=LABELS,
               diagnostics=DIAGS, checks=CHECKS, lengths=tuple(dataset))
    torch.cuda.reset_peak_memory_stats()
    for n, data in dataset.items():
        values, diag, doc, sizes = evaluate(model, mode, task, n, data)
        out[f"values_{n}"] = values
        out[f"diags_{n}"] = diag
        out[f"doc_{n}"] = doc
        out[f"sizes_{n}"] = sizes
        if n == 256:
            samples = 8 if task == "lm" else 32
            out["precision"] = numerical(model, data[0][:samples])
            if not np.isfinite(out["precision"]).all():
                raise FloatingPointError("Precision check failed")
            avg = values[EVALUATE.index(mode)].sum(0)/sizes.sum()
            print(key, "N=256 NLL, accuracy", avg[:2].round(6).tolist(), flush=True)
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, peak_gib=torch.cuda.max_memory_allocated()/2**30,
                        eval_seconds=perf_counter()-tic, **out)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=TMP/"trained")
    p.add_argument("--cache", type=Path, default=TMP/"training_text")
    p.add_argument("--results", type=Path, default=HERE/"results")
    tasks = ["recall", "paired", "aligned", "count", "lm"]
    p.add_argument("--tasks", nargs="+", default=tasks, choices=tasks)
    args = p.parse_args()
    print(configure(), flush=True)
    start = perf_counter()
    results = args.results/"raw"
    results.mkdir(parents=True, exist_ok=True)
    for task in args.tasks:
        dataset = ({256: lm_windows(args.cache)} if task == "lm" else
                   {n: synth(task, n) for n in LENGTHS})
        for seed in SEEDS:
            for mode in (LM_TRAIN if task == "lm" else TASK_TRAIN):
                evaluate_run(args.folder, results, f"{task}_{mode}_{seed}", dataset)
        print(task, "elapsed", round(perf_counter()-start, 2), flush=True)


if __name__ == "__main__":
    main()
