"""Causal attention controls on post-RoPE Qwen3 vectors."""
from math import log, exp, e
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.models.qwen3 import modeling_qwen3 as qwen

if __package__:
    from .streaming import stream
else:
    from streaming import stream


def factors(q, k, mode, previous=None):
    """Prefixes only. Cloning terminal columns avoids retaining the prefill."""
    g = q.size(1) // k.size(1)
    qq = q.square().sum(-1, keepdim=True).cumsum(-2)
    kk = k.square().sum(-1, keepdim=True)
    k2, kmax = kk.cumsum(-2), kk.cummax(-2).values
    if previous is not None:
        qa, ka, km = previous
        qq, k2, kmax = qq + qa, k2 + ka, torch.maximum(kmax, km)
    state = tuple(x[:, :, -1:].clone() for x in (qq, k2, kmax))
    alpha = (qq * k2.repeat_interleave(g, 1)).clamp_min(1e-30).sqrt()
    native = q.size(-1)**-.5
    if mode == "norm":
        scale = alpha.reciprocal()
    elif mode.startswith("geo"):
        scale = (alpha * native).pow(int(mode[3:])/100) / alpha
    elif mode == "native" or mode.startswith("t"):
        fraction = 1 if mode == "native" else int(mode[1:]) / 1000
        scale = torch.full_like(alpha, native * fraction)
    else:
        raise ValueError(mode)
    # If positivity ceases to be guaranteed, shift by C-1 before expanding
    # exp. The resulting kernel is proportional to 1 + z/C with C>=1.
    if mode == "norm":
        guard = torch.ones_like(scale)
    else:
        bound = q.norm(dim=-1, keepdim=True)*kmax.sqrt().repeat_interleave(g, 1)*scale
        guard = (bound/0.999).clamp_min(1.)
    return alpha, scale, guard, state


def rows(q, k, v, alpha, scale, guard):
    """Last position, on this exact trajectory. Preserve the head grouping."""
    b, h, n, d = q.shape
    g = k.size(1)
    query = q[:, :, -1].reshape(b, g, h//g, d)
    s = scale[:, :, -1].reshape(b, g, h//g, 1)
    raw = (query @ k.transpose(-1, -2)) * s
    center = k[:, :, :7*n//8].mean(-2, keepdim=True)
    radius = (k-center).norm(dim=-1).amax(-1, keepdim=True)
    z = raw - (query @ center.transpose(-1, -2)) * s
    bound = query.norm(dim=-1) * radius * s.squeeze(-1)
    lz = z.logsumexp(-1)
    p = z.softmax(-1)
    lower = z.unflatten(-1, (-1, 16)).mean(-1).logsumexp(-1) + log(16)

    def last(x):
        return x[:, :, -1].reshape(b, g, h//g)

    stats = (z.amin(-1), z.amax(-1), lz, bound, lz - (p*z).sum(-1),
             p.amax(-1), last(alpha*scale), last(scale), raw.logsumexp(-1), lower)
    weight = 1 + raw / last(guard).unsqueeze(-1)
    linear = weight / weight.sum(-1, keepdim=True)

    def errors(diff):
        return diff.abs().sum(-1)*.5, (diff @ v).square().mean(-1).sqrt()

    mtv, merr = errors(p - 1/n)
    ltv, lerr = errors(p - linear)
    frac = (guard > 1).float().mean(-2).reshape(b, g, h//g)
    cap = (e-2)*exp(n**-.5)/n  # applicable only at norm
    diag = (mtv, ltv, merr, lerr, raw.norm(dim=-1), frac, weight.amin(-1),
            last(scale)*d**.5, torch.full_like(mtv, cap))
    return (torch.stack(stats, -1).reshape(b, h, -1),
            torch.stack(diag, -1).reshape(b, h, -1))


class Attention:
    """No external KV cache. Supply attention_mask={'full_attention': None}.

    Causality is imposed by SDPA or the prefix scan. In timing mode this
    object owns the per-layer state and the caller supplies position_ids.
    """
    def __init__(self, mode, kind="exact", capture=False, cache=False):
        self.mode, self.kind = mode, kind
        self.capture, self.cache = capture, cache
        self.stats, self.diag, self.past = [], [], {}
        self.calls = 0

    def __enter__(self):
        self.hook = patch.object(qwen, "eager_attention_forward", self)
        self.hook.start()
        return self

    def __exit__(self, *args):
        self.hook.stop()
        del self.hook

    def __call__(self, module, query, key, value, attention_mask, scaling, dropout=0., **kw):
        if (attention_mask is not None or module.training or dropout or kw.get("sliding_window")
                or query.size(-2) != key.size(-2) or query.dtype != torch.float32
                or abs(scaling - query.size(-1)**-.5) > 1e-7):
            raise RuntimeError("Expected FP32 unpadded Qwen3 without an external KV cache")
        self.calls += 1
        layer = module.layer_idx
        prior, state = self.past.get(layer, (None, None))
        if self.kind == "mean":
            out, state = stream(query, key, value, None, "mean", state)
        else:
            alpha, scale, guard, prior = factors(query, key, self.mode, prior)
            if self.kind == "linear":
                out, state = stream(query, key, value, scale/guard, "taylor", state)
            elif self.kind == "exact":
                single = state is not None
                if single:
                    if query.size(-2) != 1:
                        raise ValueError("Expected single-token cached continuation")
                    key = torch.cat((state[0], key), dim=-2)
                    value = torch.cat((state[1], value), dim=-2)
                if self.cache:
                    state = key, value
                if self.capture:
                    stat, diag = rows(query, key, value, alpha, scale, guard)
                    self.stats.append(stat)
                    self.diag.append(diag)
                g = module.num_key_value_groups
                with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                    out = F.scaled_dot_product_attention(
                        query*scale, qwen.repeat_kv(key, g), qwen.repeat_kv(value, g),
                        is_causal=not single, scale=1.)
            else:
                raise ValueError(self.kind)
        if self.cache:
            self.past[layer] = prior, state
        return out.transpose(1, 2).contiguous(), None
