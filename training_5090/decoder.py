"""Causal decoder with interchangeable attention laws and shared parameter layout."""
import math

import torch
from torch import nn
from torch.nn import functional as F

# Inference also includes the projected-vector control from the Qwen study.
LM_TRAIN = ("standard", "guo", "mean", "taylor")
TASK_TRAIN = ("standard", "guo", "mean", "projected")
EVALUATE = (*LM_TRAIN, "projected")
SEEDS = (1701, 1702, 1703)
# (updates, batch size, sequence length)
CURRICULUM = ((768, 64, 64), (640, 64, 128), (128, 64, 256))
LANGUAGE = ((6144, 64, 256),)


def scales(mode, x, w, q, k):
    """Per prefix and head. No learned temperature, future norms or detached scales."""
    if mode == "projected":
        qq = q.float().square().sum(-1).cumsum(-1)
        kk = k.float().square().sum(-1).cumsum(-1)
        return (qq * kk).clamp_min(1e-24).rsqrt().unsqueeze(-1)
    # w is [3 * width, width]. Share the encoding scale among Q, K and V.
    h = q.size(1)
    w2 = w.float().view(3, h, -1).square().sum(-1).amax(0)
    s2 = x.float().square().sum(-1).cumsum(-1)
    return (s2[:, None, :] * w2[None, :, None]).clamp_min(1e-12).reciprocal().unsqueeze(-1)


def attend(mode, x, w, q, k, v, count):
    if callable(mode):
        return mode(x, w, q, k, v, count)
    if mode == "standard":
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    if mode == "mean":
        return v.cumsum(-2, dtype=torch.float32) / count
    s = scales(mode, x, w, q, k)
    if mode == "taylor":
        # Keep the constant and linear terms separate. Dense training kernel.
        raw = (q @ k.transpose(-2, -1)).tril()
        denom = count + s * raw.sum(-1, keepdim=True, dtype=torch.float32)
        numer = v.cumsum(-2, dtype=torch.float32) + s * (raw @ v).float()
        return torch.where(count == 1, v.float(), numer / denom.clamp_min(1e-12))
    if mode not in ("guo", "projected"):
        raise ValueError(mode)
    # Tiny logit corrections can disappear inside BF16 softmax kernels.
    with torch.autocast(x.device.type, enabled=False):
        return F.scaled_dot_product_attention(q.float()*s, k.float(), v.float(),
                                              is_causal=True, scale=1.0)


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3*width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ln2 = nn.LayerNorm(width)
        self.up = nn.Linear(width, 4*width, bias=False)
        self.down = nn.Linear(4*width, width, bias=False)

    def forward(self, x, mode, count, diagnostics=None):
        b, t, d = x.shape
        u = self.ln1(x)
        q, k, v = (self.qkv(u).view(b, t, 3, self.heads, d//self.heads)
                   .permute(2, 0, 3, 1, 4).unbind(0))
        if diagnostics is not None:
            diagnostics(self, mode, u, q, k, v)
        a = attend(mode, u, self.qkv.weight, q, k, v, count)
        x = x + self.out(a.transpose(1, 2).reshape(b, t, d))
        return x + self.down(F.gelu(self.up(self.ln2(x)), approximate="tanh"))


class Decoder(nn.Module):
    def __init__(self, task, shape=None):
        super().__init__()
        self.task = task
        self.lm = task == "lm"
        if self.lm:
            depth, width, heads, vocab, classes = 10, 512, 8, 8192, 8192
            if shape is not None:
                depth, width, heads = shape
                if min(shape) < 1 or width % 2 or width % heads:
                    raise ValueError("Invalid decoder dimensions")
        else:
            from synthetic import VOCAB, CLASSES
            depth, width, heads, vocab, classes = 3, 128, 4, VOCAB, CLASSES[
                "recall" if task == "paired" else task]
        self.token = nn.Embedding(vocab, width)
        # Fixed Fourier positions, also defined at extrapolation lengths.
        freq = torch.exp(torch.linspace(math.log(.002), math.log(math.pi), width//2))
        angles = torch.arange(1024)[:, None] * freq
        pos = torch.cat([angles.sin(), angles.cos()], dim=1) * .014
        self.register_buffer("pos", pos, persistent=False)
        self.register_buffer("count", torch.arange(1, 1025, dtype=torch.float32)[:, None],
                             persistent=False)
        self.layers = nn.ModuleList([Block(width, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Linear(width, classes, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=.02)
        for block in self.layers:
            for m in (block.out, block.down):
                nn.init.normal_(m.weight, std=.02/math.sqrt(2*depth))
            if not self.lm:
                # Unit fan-in variance for each Q, K projection. They are independent.
                nn.init.normal_(block.qkv.weight[:2*width], std=width**-.5)

    def forward(self, ids, mode, diagnostics=None):
        t = ids.size(1)
        x = self.token(ids)
        if self.task == "paired":
            # Encode the key at its value position to isolate selection from binding.
            pair = x.view(x.size(0), t//4, 4, -1)
            x = torch.stack((pair[:, :, 0], pair[:, :, 1], pair[:, :, 1]+pair[:, :, 2],
                             pair[:, :, 3]), dim=2).reshape_as(x)
        x = x + self.pos[:t]
        for layer in self.layers:
            x = layer(x, mode, self.count[:t], diagnostics)
        return self.readout(self.norm(x if self.lm else x[:, -1]))
