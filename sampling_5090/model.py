"""Verified trained decoders and their first-layer projections."""
import csv
from hashlib import sha256
import json
import math
import sys

import torch
from torch.nn import functional as F

from corpus import ROOT

sys.path.insert(0, str(ROOT))
from training_5090.decoder import Decoder, SEEDS  # noqa: E402
from tight_5090.norms import weight2  # noqa: E402

RUNS = ROOT / "tight_5090" / "results" / "runs.csv"
LAWS = {"FF": ("trained", "guo"), "SS": ("tight_models", "SS")}
HEADS = 8
WIDTH = 512
DIM = WIDTH // HEADS


def checkpoint(law, seed):
    folder, mode = LAWS[law]
    path = ROOT / "tmp" / folder / f"lm_{mode}_{seed}.pt"
    model = Decoder("lm").eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    h = sha256()
    for p in model.parameters():
        h.update(p.detach().numpy().tobytes())
    with RUNS.open() as stream:
        [row] = [r for r in csv.DictReader(stream)
                 if (r["task"], r["mode"], r["seed"]) == ("lm", mode, str(seed))]
    if h.hexdigest() != row["final_sha256"] or h.hexdigest() != json.loads(
            path.with_suffix(".json").read_text())["final_sha256"]:
        raise ValueError(f"Checkpoint hash mismatch for {path}")
    return model, h.hexdigest()


def positions(length):
    # Same Fourier positions as Decoder, evaluated beyond its 1024 buffer.
    freq = torch.exp(torch.linspace(math.log(.002), math.log(math.pi), WIDTH // 2))
    angles = torch.arange(length)[:, None] * freq
    return torch.cat([angles.sin(), angles.cos()], dim=1) * .014


class Layer:
    def __init__(self, model, pos):
        device = pos.device
        self.pos = pos
        block = model.layers[0]
        self.embed = model.token.to(device)
        self.ln = block.ln1.to(device)
        self.weight = block.qkv.weight.detach().to(device)

    def hidden(self, ids):
        return self.ln(self.embed(ids) + self.pos[:ids.numel()])

    def kv(self, x):
        raw = F.linear(x, self.weight[WIDTH:])
        projected = raw.view(-1, 2, HEADS, DIM).permute(1, 2, 0, 3)
        return projected.contiguous().double().unbind(0)

    def query(self, x):
        return F.linear(x[-1], self.weight[:WIDTH]).view(HEADS, DIM).double()


def weight_scale(w, law):
    w = w.double().reshape(3, HEADS, DIM, WIDTH)
    if law == "FF":
        return w.square().sum(dim=(-1, -2)).amax(0)
    gram = w @ w.transpose(-1, -2)
    return torch.linalg.eigvalsh(gram)[..., -1].amax(0)


def input_scale(x, law):
    x = x.double()
    if law == "FF":
        return x.square().sum()
    # Final causal row only. No N by N Gram matrix.
    return torch.linalg.eigvalsh(x.T @ x)[-1]


def training_input_estimate(x):
    """Evaluate the SS training solver at the final row via a 512 by 512 Gram.

    Its 14 normalized power steps on XX^T starting from 1 give a vector
    proportional to X (X^T X)^13 X^T 1. The residual calculation and
    tr[(X^T X)^4] also stay in feature space.
    """
    x = x.double()
    g = x.T @ x
    c = x.sum(0)
    for _ in range(13):
        c = F.normalize(g @ c, dim=0)
    gc = g @ c
    length2 = c @ gc
    r = (gc @ gc) / length2
    e = gc - r * c
    residual2 = (e @ (g @ e) / length2).clamp_min(0)
    moment = (g @ g).square().sum()
    other = (moment - r.pow(4)).clamp_min(1e-16).pow(.25)
    cap = .5 * (r + other + ((r - other).square() + 4 * residual2).clamp_min(1e-20).sqrt())
    return torch.minimum(moment.pow(.25), cap)


def training_ratio(x, w, law, sx, sw):
    """Training denominator / direct denominator in FP64, same inputs."""
    if law == "FF":
        return torch.ones_like(sw)
    return (training_input_estimate(x) / sx) * (weight2(w.double(), HEADS, True) / sw)
