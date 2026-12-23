"""Causal mean and first-order Taylor attention with per-KV-head summaries."""
import torch
import torch.nn.functional as F


def _prefix_sum(x, prior):
    s = x.cumsum(-2, dtype=torch.float32)
    if prior is not None:
        s.add_(prior)
    # A view of the last position would keep the entire prefill allocation alive.
    return s, s[..., -1:, :].clone()


def _linear(q, k, v, prior):
    """For each t, accumulate q_t @ sum_{i<=t}(k_i v_i^T).

    q has shape [batch, kv heads, repetitions, length, width]. Each KV head
    supplies one matrix per block, shared by its repetitions of query heads.
    Only the diagonal blocks need a triangular mask.
    """
    b, g, r, t, d = q.shape
    if t == 1:
        kv = k.transpose(-2, -1) @ v
        if prior is not None:
            kv.add_(prior)
        return (q.squeeze(-2) @ kv).unsqueeze(-2), kv

    block = min(64, t)
    pad = (-t) % block
    if pad:
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    m = (t + pad) // block
    k = k.reshape(b, g, m, block, d)
    v = v.reshape(b, g, m, block, d)
    q = q.reshape(b, g, r, m, block, d).transpose(2, 3).reshape(b, g, m, r*block, d)
    scores = q @ k.transpose(-2, -1)
    scores.view(b, g, m, r, block, block).tril_()
    local = scores @ v
    del scores
    totals = (k.transpose(-2, -1) @ v).cumsum(2)
    if prior is not None:
        totals.add_(prior.unsqueeze(2))
    last = totals[:, :, -1].clone()
    if m > 1 or prior is not None:
        first = torch.zeros_like(last) if prior is None else prior
        earlier = torch.cat((first.unsqueeze(2), totals[:, :, :-1]), dim=2)
        del totals
        # The exclusive scan accounts for all complete preceding blocks.
        local.flatten(0, 2).baddbmm_(q.flatten(0, 2), earlier.flatten(0, 2))
    result = local.view(b, g, m, r, block, d).transpose(2, 3).reshape(b, g, r, m*block, d)
    return result[..., :t, :], last


def stream(query, key, value, scale, mode, state=None):
    """Evaluate an unpadded causal segment and return output plus reusable state.

    Inputs [B,H,T,D], [B,G,T,D], [B,G,T,D] are new positions only, H % G = 0.
    For Taylor, scale [B,H,T,1] multiplies raw dot products. The caller must
    ensure 1 + scale*q.k is nonnegative and the row has positive total mass.
    Mean ignores scale. Call under inference_mode with autocast disabled.
    Accumulation is in FP32 and output has the query's shape and dtype.
    State stores (token count, sum V, sum K, sum K^T V) per KV head. For
    mean the last two entries are None. No historical token arrays persist.
    """
    b, h, t, d = query.shape
    g = key.size(1)
    if (not t or h % g or key.shape != (b, g, t, d) or value.shape != key.shape
            or mode not in ("mean", "taylor")):
        raise ValueError("Invalid causal GQA segment or mode")
    offset, sv, sk, kv = (0, None, None, None) if state is None else state
    if state is not None and ((sk is None) != (mode == "mean") or sv.shape != (b, g, 1, d)):
        raise ValueError("Incompatible streaming state")
    counts = torch.arange(offset+1, offset+t+1, device=query.device, dtype=torch.float32)[:, None]
    vs, sv = _prefix_sum(value, sv)
    r = h // g
    if mode == "mean":
        out = vs.div_(counts).to(query.dtype).repeat_interleave(r, dim=1)
        return out, (offset+t, sv, None, None)

    q = query.reshape(b, g, r, t, d).float()
    a = scale.reshape(b, g, r, t, 1).float()
    ks, sk = _prefix_sum(key, sk)
    denom = (q * ks.unsqueeze(2)).sum(-1, keepdim=True).mul_(a).add_(counts)
    del ks
    linear, kv = _linear(q, key.float(), value.float(), kv)
    out = linear.mul_(a).add_(vs.unsqueeze(2)).div_(denom)
    return out.reshape(b, h, t, d).to(query.dtype), (offset+t, sv, sk, kv)
