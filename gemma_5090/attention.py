"""Gemma 4 attention comparison with full-prefix and sliding-window support.

Pass both mask keys as None and disable the external HF cache. Each local
query uses only its actual visible keys (including itself). The Q/K norm
sums have exactly the same span. Cached linear and mean layers retain the
visible values, plus keys for Taylor, for eviction on a subsequent update.
Gemma's shared layers receive the source layer's new K/V projections from
Transformers. Each layer has its own cache entry, including shared layers.
"""
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.models.gemma4 import modeling_gemma4 as gemma

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_5090.scale.attention import rows
from qwen_5090.scale.streaming import _linear, stream


def _rolling(x, window):
    result = x.cumsum(-2)
    if window is not None and x.size(-2) > window:
        result[..., window:, :] = result[..., window:, :] - result[..., :-window, :]
    return result


def _append(old, new, window):
    """Return only the most recent window, with no views retaining evicted rows."""
    if old is None:
        return new[..., -window:, :].clone()
    return torch.cat((old[..., 1:, :] if old.size(-2) == window else old, new), dim=-2)


def factors(q, k, mode, native, window=None, previous=None, cache=False):
    group = q.size(1) // k.size(1)
    qq = q.square().sum(-1, keepdim=True)
    kk = k.square().sum(-1, keepdim=True)
    state = None
    if window is not None and previous is not None:
        # During cached decode the two scalar histories are at most W long.
        q2 = _append(previous[0], qq, window)
        k2 = _append(previous[1], kk, window)
        state = q2, k2
        qa, ka, km = q2.sum(-2, True), k2.sum(-2, True), k2.amax(-2, True)
    else:
        qa, ka = _rolling(qq, window), _rolling(kk, window)
        if window is not None and k.size(-2) > window and mode != "norm":
            km = F.max_pool1d(F.pad(kk.squeeze(-1), (window-1, 0)), window, 1).unsqueeze(-1)
        else:
            km = kk.cummax(-2).values
        if previous is not None:
            qa, ka = qa + previous[0], ka + previous[1]
            km = torch.maximum(km, previous[2])
        if cache:
            if window is None:
                state = tuple(x[..., -1:, :].clone() for x in (qa, ka, km))
            else:
                state = _append(None, qq, window), _append(None, kk, window)
    alpha = (qa * ka.repeat_interleave(group, 1)).clamp_min(1e-30).sqrt()
    if mode == "norm":
        scale = alpha.reciprocal()
    elif mode.startswith("geo"):
        scale = (alpha*native).pow(int(mode[3:])/100)/alpha
    elif mode == "native" or mode.startswith("t"):
        scale = torch.full_like(alpha, native * (1 if mode == "native" else int(mode[1:])/1000))
    else:
        raise ValueError(mode)
    if mode == "norm":
        guard = torch.ones_like(scale)
    else:
        bound = qq.sqrt()*km.sqrt().repeat_interleave(group, 1)*scale
        guard = (bound/.999).clamp_min(1.)
    return alpha, scale, guard, state


def _local_prefill(q, k, v, scale, window):
    """Difference of two causal scans. No full attention matrix or per-token D² history."""
    b, h, n, d = q.shape
    g = k.size(1)
    counts = torch.arange(1, n+1, device=q.device, dtype=q.dtype).clamp_max_(window)[:, None]
    vs = _rolling(v, window)
    sv = vs[..., -1:, :].clone()
    if scale is None:
        return vs.div_(counts).repeat_interleave(h//g, 1), (window, sv, None, None)
    query = q.reshape(b, g, h//g, n, d)
    a = scale.reshape(b, g, h//g, n, 1)
    ks = _rolling(k, window)
    sk = ks[..., -1:, :].clone()
    denom = (query * ks.unsqueeze(2)).sum(-1, keepdim=True).mul_(a).add_(counts)
    del ks
    # For row i >= W remove the prefix through i-W, queried with q_i.
    linear, kv = _linear(query, k, v, None)
    old, removed = _linear(query[..., window:, :], k[..., :-window, :], v[..., :-window, :], None)
    linear[..., window:, :].sub_(old)
    kv.sub_(removed)
    out = linear.mul_(a).add_(vs.unsqueeze(2)).div_(denom)
    return out.reshape(b, h, n, d), (window, sv, sk, kv)


def local_stream(q, k, v, scale, window, state=None, cache=False):
    """Single prefill followed by individual cached steps. Explicit O(Wd) eviction history."""
    prior = old_k = old_v = None
    if state is not None:
        prior, old_k, old_v = state
        if prior[0] == window:
            count, sv, sk, kv = prior
            ev = old_v[..., :1, :]
            if scale is not None:
                ek = old_k[..., :1, :]
                sk, kv = sk - ek, kv - ek.transpose(-1, -2) @ ev
            prior = count - 1, sv - ev, sk, kv
    if q.size(-2) > window:
        out, summary = _local_prefill(q, k, v, scale, window)
    else:
        out, summary = stream(q, k, v, scale, "mean" if scale is None else "taylor", prior)
    if not cache:
        return out, None
    history = None if scale is None else _append(old_k, k, window)
    return out, (summary, history, _append(old_v, v, window))


def _tiled_softmax(q, k, v, mask=None, causal=False):
    """Exact FP32 fallback for wide heads, without an N by N logits array."""
    n = q.size(-2)
    # Limit each score tile to 128 MiB. Causal prefill only needs keys up
    # to the end of its current tile, with a triangular mask on that tile.
    row_bytes = q.size(0)*q.size(1)*k.size(-2)*q.element_size()
    block = min(512, n, max(1, (128 << 20)//row_bytes))
    if causal:
        upper = torch.ones(block, block, device=q.device, dtype=torch.bool).triu_(1)
    out = torch.empty_like(q)
    for i in range(0, n, block):
        j = min(n, i+block)
        end = j if causal else k.size(-2)
        z = q[..., i:j, :] @ k[..., :end, :].transpose(-2, -1)
        if causal:
            z[..., i:].masked_fill_(upper[:j-i, :j-i], -torch.inf)
        if mask is not None:
            z.add_(mask[..., i:j, :end])
        out[..., i:j, :] = z.softmax(-1) @ v[..., :end, :]
        del z
    return out


def _sdpa(q, k, v, mask=None, causal=False):
    def fused():
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal, scale=1.)
    if not q.is_cuda:
        return fused()
    params = torch.backends.cuda.SDPAParams(q, k, v, mask, 0., causal, False)
    if torch.backends.cuda.can_use_efficient_attention(params):
        try:
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                return fused()
        except RuntimeError as error:
            # Some builds accept the shape in the selector but ship no
            # matching CUDA kernel. Propagate OOM and unrelated failures.
            if not any(x in str(error).lower() for x in ("no kernel", "no available kernel")):
                raise
    return _tiled_softmax(q, k, v, mask, causal)


def local_softmax(q, k, v, window):
    """Batch independent 2W-key tiles across the head axis, using one W × 2W mask."""
    b, h, n, d = q.shape
    first = _sdpa(q[:, :, :window], k[:, :, :window], v[:, :, :window], causal=True)
    if n <= window:
        return first
    pad = (-n) % window
    if pad:
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    def pairs(x):
        # Tile j uses key/value blocks j and j+1. Its queries are in block j+1.
        return x.unfold(-2, 2*window, window).transpose(-2, -1).flatten(1, 2)
    query = q[:, :, window:].reshape(b, -1, window, d)
    i = torch.arange(window, device=q.device)[:, None]
    j = torch.arange(2*window, device=q.device)[None, :]
    excluded = (j <= i) | (j > i+window)
    mask = torch.zeros(window, 2*window, dtype=q.dtype, device=q.device).masked_fill_(excluded, -torch.inf)
    rest = _sdpa(query, pairs(k), pairs(v), mask)
    return torch.cat((first, rest.reshape(b, h, -1, d)[:, :, :n-window]), dim=2)


class Attention:
    """Patch the Gemma 4 eager entry point after its per-layer RoPE and Q/K norms.

    Use attention_mask={"full_attention":None, "sliding_attention":None},
    use_cache=False, explicit position_ids. This object maintains all cache state
    itself. Diagnostics apply to uncached prefill with visible lengths divisible by 16.
    """
    def __init__(self, mode, kind="exact", capture=False, cache=False):
        self.mode, self.kind = mode, kind
        self.capture, self.cache = capture, cache
        self.stats, self.diag, self.past, self.windows = [], [], {}, []
        self.calls = 0

    def __enter__(self):
        self.hook = patch.object(gemma, "eager_attention_forward", self)
        self.hook.start()
        return self

    def __exit__(self, *args):
        self.hook.stop()
        del self.hook

    def __call__(self, module, query, key, value, attention_mask, dropout=0., scaling=None,
                 softcap=None, sliding_window=None, **kw):
        if (attention_mask is not None or module.training or dropout or softcap is not None
                or not getattr(module, "is_causal", True)
                or any(x.dtype != torch.float32 for x in (query, key, value))
                or query.size(-2) != key.size(-2) or sliding_window != module.sliding_window
                or scaling is None or abs(scaling-module.scaling) > 1e-7):
            raise RuntimeError("Expected FP32 unpadded Gemma 4 without an external KV cache or softcap")
        if query.is_cuda and torch.backends.cuda.matmul.allow_tf32:
            raise RuntimeError("Disable TF32 for Gemma study")
        self.calls += 1
        layer = module.layer_idx
        window = sliding_window
        if layer not in self.past:
            self.windows.append(window)
        prior, state = self.past.get(layer, (None, None))
        single = state is not None
        if single and (query.size(-2) != 1 or self.capture):
            raise ValueError("Cached continuation requires a single token and capture=False")
        if self.kind != "mean":
            alpha, scale, guard, prior = factors(query, key, self.mode, scaling, window,
                                                  prior, self.cache)
        if self.kind in ("mean", "linear"):
            s = None if self.kind == "mean" else scale/guard
            if window is None:
                out, state = stream(query, key, value, s, "mean" if s is None else "taylor", state)
            else:
                out, state = local_stream(query, key, value, s, window, state, self.cache)
        elif self.kind == "exact":
            if single:
                if window is None:
                    key, value = (torch.cat((old, x), dim=-2) for old, x in zip(state, (key, value)))
                else:
                    key, value = (_append(old, x, window) for old, x in zip(state, (key, value)))
            if self.cache:
                if window is not None and not single:
                    state = (_append(None, key, window), _append(None, value, window))
                else:
                    state = key, value
            if self.capture:
                span = query.size(-2) if window is None else min(window, query.size(-2))
                if span % 16:
                    raise ValueError("Capture requires a whole number of 16-key groups")
                # The final row uses visible keys only. Guard frequency is over the whole prefill.
                stat, diag = rows(query[:, :, -span:], key[:, :, -span:], value[:, :, -span:],
                                  alpha, scale, guard)
                diag[..., 7] = scale[:, :, -1, 0] / scaling
                self.stats.append(stat)
                self.diag.append(diag)
            g = module.num_key_value_groups
            k, v = gemma.repeat_kv(key, g), gemma.repeat_kv(value, g)
            q = query*scale
            if window is not None and not single:
                out = local_softmax(q, k, v, window)
            else:
                out = _sdpa(q, k, v, causal=not single)
        else:
            raise ValueError(self.kind)
        if self.cache:
            self.past[layer] = prior, state
        return out.transpose(1, 2).contiguous(), None
