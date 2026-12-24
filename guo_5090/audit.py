"""Dense FP64 trajectory diagnostics on a fixed subset of the final test set."""
import math

import numpy as np
import torch

from guo_5090.block import LAWS, ff_scale


def distances(x, y):
    """Signed-vector L2 and pure-state trace distance for real unit rows.

    The product form avoids cancellation when |<x,y>| is close to one.
    """
    l2 = (x-y).norm(dim=-1)
    trace = .5 * l2 * (x+y).norm(dim=-1)
    return l2, trace


def describe_block(layer, paths, uniform):
    n = uniform.size(0)
    ref = paths["guo"]
    new = {}
    diag = {}
    for mode in LAWS:
        new[mode], diag[mode] = layer(paths[mode], mode, audit=True)
    stats = {"denominator": ff_scale(layer.qkv.weight, n).expand(ref.size(0)),
             "guo_max_abs_score": diag["guo"]["max_logit"].amax(-1)}
    for mode in LAWS:
        out = new[mode]
        stats[mode+"_norm_error"] = (out.norm(dim=-1)-1).abs().amax(-1)
        for key in ("gamma1", "gamma2"):
            nums = diag[mode][key]
            stats[mode+"_"+key+"_min"] = nums.amin(-1)
            stats[mode+"_"+key+"_last"] = nums[:, -1]
        if mode != "mean":
            tv = .5 * (diag[mode]["probs"]-uniform).abs().sum(-1)
            stats[mode+"_row_tv_mean"] = tv.mean(-1)
            stats[mode+"_row_tv_max"] = tv.amax(-1)
        if mode == "guo":
            continue
        l2, trace = distances(new["guo"], out)
        stats[mode+"_l2_mean"] = l2.mean(-1)
        stats[mode+"_l2_max"] = l2.amax(-1)
        stats[mode+"_l2_last"] = l2[:, -1]
        stats[mode+"_trace_mean"] = trace.mean(-1)
        stats[mode+"_trace_max"] = trace.amax(-1)
        stats[mode+"_trace_last"] = trace[:, -1]
        stats[mode+"_infidelity_mean"] = trace.square().mean(-1)
        if mode == "standard":
            continue
        # The same exact Guo input for both paths. Independent of accumulated drift.
        fixed, info = layer(ref, mode, audit=True)
        probs = uniform if mode == "mean" else info["probs"]
        delta = .5 * (diag["guo"]["probs"] - probs).abs().sum(-1)
        stats[mode+"_fixed_tv_max"] = delta.amax(-1)
        stats[mode+"_fixed_attn_l2_max"] = (diag["guo"]["attn"] - info["attn"]).norm(dim=-1).amax(-1)
        stats[mode+"_fixed_hidden_l2_max"] = (new["guo"] - fixed).norm(dim=-1).amax(-1)
        for key in ("gamma1", "gamma2"):
            stats[mode+"_fixed_"+key+"_min"] = info[key].amin(-1)
    return new, stats


def validate(columns, data, n):
    if not np.isfinite(data).all():
        raise FloatingPointError("Nonfinite audit")
    eps = 5e-12
    delta = 1/n
    limits = {"guo_max_abs_score": delta,
              "mean_fixed_tv_max": math.tanh(delta/2),
              "taylor_fixed_tv_max": math.exp(delta)*delta**2/(2*(1-delta))}
    for i, key in enumerate(columns):
        a = data[..., i]
        if ("_gamma" in key or key == "denominator") and a.min() <= 1e-12:
            raise ArithmeticError(f"Degenerate {key}")
        if key.endswith("_norm_error") and a.max() > eps:
            raise ArithmeticError(f"Non-unit output in {key}")
        if key in limits and a.max() > limits[key]+eps:
            raise ArithmeticError(f"Violation of {key} bound")


@torch.no_grad()
def audit(model, ids):
    """Return FP64 logits [example,law,class] and stats [example,layer,metric]."""
    x = model.encode(ids)
    if x.dtype != torch.float64:
        raise ValueError("The numerical audit requires FP64")
    n = ids.size(-1)
    uniform = x.new_ones(n, n).tril()
    uniform = uniform / uniform.sum(-1, keepdim=True)
    paths = dict.fromkeys(LAWS, x)
    records = []
    for layer in model.layers:
        paths, row = describe_block(layer, paths, uniform)
        records.append(torch.stack(list(row.values()), -1))
    columns = np.array(list(row))
    data = torch.stack(records, 1).cpu().numpy()
    logits = torch.stack([model.classify(paths[m]) for m in LAWS], 1).cpu().numpy()
    validate(columns, data, n)
    if not np.isfinite(logits).all():
        raise FloatingPointError("Nonfinite logits")
    return columns, data, logits


@torch.no_grad()
def predict(model, ids, size=64):
    """All held-out predictions at training precision."""
    chunks = []
    for x in ids.split(size):
        chunks.append(torch.stack([model(x, law) for law in LAWS], dim=1))
    z = torch.cat(chunks).cpu().numpy()
    if z.dtype != np.float32 or not np.isfinite(z).all():
        raise FloatingPointError("Expected finite FP32 test logits")
    return z
