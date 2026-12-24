"""Frozen swaps, row diagnostics and spectral checks for the trained decoders."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from study import HERE, TMP, NORMS, MULT, CONTROLS, SEEDS, configure, Law
from norms import scales
from decoder import Decoder
from evaluate import lm_windows, synth
from train import digest
from synthetic import LENGTHS

LM_MODES = (*NORMS, "t031", "t125", "t750")
FIELDS = ("loss", "correct", "tv", "match")
DIAG = ("score_l2", "entropy", "pmax", "row_tv_mean", "row_tv_taylor",
        "negative_linear", "guarded", "scale", "beta", "raw_logZ", "B",
        "logZ_lower", "logZ", "tightening")
SWAPS = ("trained", "taylor", "mean")


def code(mode):
    return {"guo": "FF", "standard": "t1000"}.get(mode, mode)


class Probe:
    """Last query of 16 full windows, all layers and heads, exact trajectory."""
    def __init__(self):
        self.layers = []

    def __call__(self, x, w, q, k, scale, sx, sw):
        b, h, n, d = q.shape
        s = scale[:, :, -1]
        # Evaluate row statistics in double to resolve small normalized differences.
        query, key = q[:, :, -1:].double(), k.double()
        z = (query @ key.transpose(-1,-2)).squeeze(-2) * s
        p = z.softmax(-1)
        if sx is None:
            sx, sw = scales(x, w, h, "SS")
            beta = sx[:, -1:] * sw * s.squeeze(-1)
            guard = (query.norm(dim=-1)*key.norm(dim=-1).amax(-1, True)*s/.999).clamp_min(1)
        else:
            beta = torch.ones_like(s.squeeze(-1))
            guard = torch.ones_like(s)
        ff = x.square().sum((1,2))[:,None] * w.view(3,h,-1).square().sum(-1).amax(0)
        linear = 1+z/guard
        linear = linear/linear.sum(-1, True)
        center = key[:,:,:7*n//8].mean(-2, True)
        centered = z - (query*center).sum(-1)*s
        B = (query.norm(dim=-1)*s).squeeze(-1)*(key-center).norm(dim=-1).amax(-1)
        lower = centered.unflatten(-1, (-1,16)).mean(-1).logsumexp(-1) + math.log(16)
        self.layers.append(torch.stack((
            z.norm(dim=-1), -torch.special.xlogy(p,p).sum(-1), p.amax(-1),
            (p-1/n).abs().sum(-1)/2, (p-linear).abs().sum(-1)/2, z.amin(-1)<-1,
            guard.squeeze(-1)>1, s.squeeze(-1), beta, z.logsumexp(-1), B,
            lower, centered.logsumexp(-1), ff*s.squeeze(-1)
        ), dim=-1))


def score(logits, y, mask, ref, top):
    nll = -logits.log_softmax(-1).gather(-1,y.unsqueeze(-1)).squeeze(-1)
    greedy = logits.argmax(-1)
    tv = (logits.softmax(-1)-ref).abs().sum(-1, dtype=torch.float64)/2
    values = torch.stack((nll, greedy==y, tv, greedy==top), -1)
    return values if mask is None else (values*mask.unsqueeze(-1)).sum(1)


def assess(model, mode, data):
    x, y, mask, doc, sizes = data
    scores = []
    batch = 16 if model.lm else min(256, 65536//x.size(1))
    for i in range(0, len(x), batch):
        sl = slice(i, i+batch)
        if mode == "mean":
            a = b = c = model(x[sl], "mean")
        else:
            a = model(x[sl], mode if mode in CONTROLS else Law(code(mode)))
            b = model(x[sl], Law(code(mode), "taylor"))
            c = model(x[sl], "mean")
        ref, top = a.softmax(-1), a.argmax(-1)
        m = mask[sl] if mask is not None else None
        scores.append(torch.stack([score(u, y[sl], m, ref, top) for u in (a,b,c)]))
    values = torch.cat(scores, dim=1).cpu().numpy()
    if not np.isfinite(values).all() or values[0,:,2].any():
        raise ArithmeticError("Invalid swap metrics")
    return values, doc, sizes


@torch.inference_mode()
def evaluate(task, mode, seed, args, dataset):
    from checks import check
    key = f"{task}_{mode}_{seed}"
    folder = args.baseline if mode in CONTROLS else args.folder
    log = json.loads((folder/f"{key}.json").read_text())
    path = args.results/"raw"/f"{key}.npz"
    out = dict(run=json.dumps(log), fields=FIELDS, modes=SWAPS)
    elapsed, peak = 0., 0.
    if path.is_file():
        with np.load(path) as z:
            if json.loads(str(z["run"])) != log:
                raise ValueError("Different training run in archive")
            if tuple(z["lengths"]) == tuple(dataset):
                return
            if not set(z["lengths"]) < set(dataset):
                raise ValueError("Only adding lengths is supported")
            out.update(dict(z))
            elapsed, peak = float(out.pop("eval_seconds")), float(out.pop("peak_gib"))
    start = perf_counter()
    model = Decoder("paired" if task=="aligned" else task)
    model.load_state_dict(torch.load(folder/f"{key}.pt", map_location="cpu", weights_only=True))
    if digest(model) != log["final_sha256"]:
        raise ValueError("Checkpoint mismatch")
    model.eval().cuda()
    torch.cuda.reset_peak_memory_stats()
    out["lengths"] = tuple(dataset)
    for n, data in dataset.items():
        if f"values_{n}" in out:
            continue
        values, doc, sizes = assess(model, mode, data)
        out.update({f"values_{n}":values, f"doc_{n}":doc, f"sizes_{n}":sizes})
    if mode != "mean" and "rows" not in out:
        probe = Probe()
        x = dataset[256][0][:16]
        model(x, Law(code(mode), probe=probe))
        rows = torch.stack(probe.layers,1).cpu().numpy()
        if not np.isfinite(rows).all() or (mode in (*NORMS, "guo") and rows[...,0].max()>1.0001):
            raise ArithmeticError("Unexpected row diagnostics")
        out.update(diagnostics=DIAG, rows=rows)
        if mode in NORMS:
            out.update(check(model, mode, x[:1]))
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, peak_gib=max(peak, torch.cuda.max_memory_allocated()/2**30),
                        eval_seconds=elapsed+perf_counter()-start, **out)
    tmp.replace(path)
    avg = out["values_256"][0].sum(0)/out["sizes_256"].sum()
    print(key, "n=256 loss/acc", avg[:2].round(6).tolist(),
          "seconds", round(perf_counter()-start,2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=TMP/"tight_models")
    p.add_argument("--baseline", type=Path, default=TMP/"trained")
    p.add_argument("--cache", type=Path, default=TMP/"training_text")
    p.add_argument("--results", type=Path, default=HERE/"results")
    p.add_argument("--tasks", nargs="+", default=["paired","aligned","count","lm"],
                   choices=["paired","aligned","count","lm"])
    p.add_argument("--modes", nargs="+", choices=CONTROLS+NORMS+MULT)
    args = p.parse_args()
    (args.results/"raw").mkdir(parents=True, exist_ok=True)
    print(configure(), flush=True)
    for task in args.tasks:
        dataset = ({256:lm_windows(args.cache)} if task=="lm" else
                   {n:synth(task,n) for n in LENGTHS})
        modes = args.modes or (*CONTROLS, *(LM_MODES if task=="lm" else NORMS+MULT))
        for mode in modes:
            for seed in SEEDS:
                evaluate(task, mode, seed, args, dataset)


if __name__ == "__main__":
    main()
