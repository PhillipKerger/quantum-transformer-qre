"""Single-head classical Guo block, with the causal mask and ideal post-LNs."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from training_5090.synthetic import CLASSES, N_KEYS, VOCAB

LAWS = ("guo", "mean", "taylor", "standard")


def unit(x):
    # Multiplying by 1/sqrt(d) undoes LayerNorm's population-variance factor.
    # Undefined for a constant row. Finiteness and margins are checked externally.
    d = x.size(-1)
    return F.layer_norm(x, (d,), eps=0.) * (d ** -.5)


def margin(x):
    return (x - x.mean(-1, keepdim=True)).norm(dim=-1)


def ff_scale(w, n):
    # Shared per-layer scale, including V. S has n unit rows by construction.
    return n * w.reshape(3, -1).square().sum(-1).amax()


def dense_attention(q, k, v, denom, law):
    """Independent dense implementation for diagnostics and normalized Taylor."""
    z = (q @ k.transpose(-1, -2)) / denom
    if law == "taylor":
        weights = (1 + z).tril()
        p = weights / weights.sum(-1, keepdim=True)
    elif law in ("guo", "standard"):
        mask = torch.ones_like(z[0], dtype=torch.bool).triu(1)
        p = z.masked_fill(mask, -torch.inf).softmax(-1)
    else:
        raise ValueError(law)
    return p @ v, p, z.tril().abs().amax(dim=-1)


class Block(nn.Module):
    def __init__(self, d, depth, first=False, align=False):
        super().__init__()
        self.qkv = nn.Linear(d, 3*d, bias=False)
        self.up = nn.Linear(d, 2*d, bias=False)
        self.down = nn.Linear(2*d, d, bias=False)
        with torch.no_grad():
            q, k, v = self.qkv.weight.chunk(3)
            if align:
                # Initial key/query equality detector. No tying during optimization.
                r = d//4
                eye = torch.eye(r) * (1.5 * math.sqrt(d))
                q.zero_()[:r, r:2*r].copy_(eye)
                k.zero_()[:r, :r].copy_(eye)
            else:
                q.normal_()
                k.normal_()
            v.normal_(std=d**-.5 if first else (d*depth)**-.5)
            self.up.weight.normal_(std=d**-.5)
            self.down.weight.normal_(std=(2*d*depth)**-.5)

    def forward(self, x, law, audit=False):
        n, d = x.shape[-2:]
        w = self.qkv.weight
        if law == "mean":
            v = F.linear(x, w[2*d:])
            a = v.cumsum(-2) / torch.arange(1, n+1, device=x.device, dtype=x.dtype)[:, None]
        else:
            q, k, v = self.qkv(x).chunk(3, -1)
            denom = math.sqrt(d) if law == "standard" else ff_scale(w, n)
            if audit or law == "taylor":
                a, p, zmax = dense_attention(q, k, v, denom, law)
            elif law in ("guo", "standard"):
                a = F.scaled_dot_product_attention(
                    (q / denom).unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1),
                    is_causal=True, scale=1.).squeeze(1)
            else:
                raise ValueError(law)
        u = x + a
        h = unit(u)
        z = h + self.down(F.gelu(self.up(h), approximate="none"))
        y = unit(z)
        if not audit:
            return y
        info = dict(gamma1=margin(u), gamma2=margin(z), attn=a)
        if law != "mean":
            info.update(probs=p, max_logit=zmax)
        return y, info


class Network(nn.Module):
    def __init__(self, task, d, depth):
        super().__init__()
        if d % 4 or d < 16 or depth < 1:
            raise ValueError("Invalid model dimensions")
        self.task = task
        self.d = d
        if task == "recall":
            self.keys = nn.Embedding(N_KEYS, d//4)
            self.values = nn.Embedding(VOCAB, d//4)
        else:
            self.tokens = nn.Embedding(VOCAB, d)
        self.layers = nn.ModuleList(Block(d, depth, first=i == 0,
            align=(i == 0 and task == "recall")) for i in range(depth))
        self.head = nn.Linear(d, CLASSES[task], bias=False)
        nn.init.normal_(self.head.weight, std=.01)

    def encode(self, ids):
        if self.task == "count":
            return unit(self.tokens(ids))
        # [OPEN, key, value, CLOSE], ending with a query in place of CLOSE.
        # Use only data available by each position. The value row encodes its
        # preceding key. Query and key-only rows occupy their own subspaces.
        key = unit(self.keys(ids[:, 1::4]))
        zero = torch.zeros_like(key)
        pair = torch.cat((key, zero, zero, unit(self.values(ids[:, 2::4]))), -1) * (2**-.5)
        only = torch.cat((zero, zero, key, zero), -1)
        left = torch.cat((zero, zero, zero, unit(self.values(ids[:, 0::4]))), -1)
        right = torch.cat((zero, zero, zero, unit(self.values(ids[:, 3::4]))), -1)
        last = unit(self.keys(ids[:, -1:]))
        one = zero[:, :1]
        query = torch.cat((one, last, one, one), -1)
        right = torch.cat((right[:, :-1], query), dim=1)
        return torch.stack((left, only, pair, right), dim=2).flatten(1, 2)

    def classify(self, x):
        return 16 * self.head(x[:, -1])

    def forward(self, ids, law):
        x = self.encode(ids)
        for layer in self.layers:
            x = layer(x, law)
        return self.classify(x)
