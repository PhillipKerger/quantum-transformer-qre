"""Sampling, sufficient statistics and independent full-row diagnostics.

q: [H,d], k and v: [H,N,d], scale: [H]. All kernels operate in FP64.
"""
import math

import torch


def dot(keys, q):
    return torch.bmm(keys, q.unsqueeze(-1)).squeeze(-1)


def combine(coefficients, values):
    return torch.bmm(coefficients.unsqueeze(1), values).squeeze(1)


def exact(q, k, v, scale):
    z = dot(k, q) * scale[:, None]
    return combine(torch.softmax(z, dim=-1), v)


def moments(k, v):
    return k.sum(1), v.sum(1), torch.bmm(k.transpose(1, 2), v)


def taylor(q, stats, scale, n):
    sk, sv, skv = stats
    qs = q * scale[:, None]
    numerator = sv + combine(qs, skv)
    return numerator / (n + (qs * sk).sum(-1, keepdim=True))


def max_key_norm(k):
    return torch.linalg.vector_norm(k, dim=-1).amax(dim=-1)


def cauchy(q, max_norm, scale):
    # Small slack for FP64 reductions on the stored projections.
    return (1 + 1e-12) * q.norm(dim=-1) * max_norm * scale


def propose(q, k, scale, bound, batch, count, gen):
    """Return uniformly sampled indices and their independent accept/reject flags."""
    h, n, _ = k.shape
    head = torch.arange(h, device=k.device)[:, None]
    ids = torch.randint(n, (h, batch * count), device=k.device, generator=gen)
    z = dot(k[head, ids], q) * scale[:, None]
    u = torch.rand(z.shape, dtype=z.dtype, device=z.device, generator=gen)
    accepted = u < (z - bound[:, None]).exp()
    return ids.view(h, batch, count), accepted.view(h, batch, count)


def sample(q, k, v, scale, bound, budgets, repeats, gen, first_chunk=None):
    """Return nested vector estimates, logical stopping times and padded K reads.

    Caller supplies a valid upper envelope for each score in its head.
    RNG stream must be independent of all input data. Chunking is only for
    vectorization. A shortfall always extends the original proposal stream.
    """
    h, n, _ = k.shape
    m = budgets[-1]
    if first_chunk is None:
        # Jensen if ||z||_2 <= 1. A lower acceptance rate only costs more chunks.
        upper = math.exp(float(bound.max()) + 1 / math.sqrt(n))
        first_chunk = math.ceil((m + 8 * math.sqrt(m) + 64) * upper)
    ids, keep = propose(q, k, scale, bound, repeats, first_chunk, gen)
    while int(keep.sum(-1).amin()) < m:
        more, flags = propose(q, k, scale, bound, repeats, first_chunk, gen)
        ids = torch.cat([ids, more], dim=-1)
        keep = torch.cat([keep, flags], dim=-1)

    # Find each success's first position, including ties in the prefix counts.
    rank = torch.arange(1, m + 1, dtype=torch.int32, device=k.device)
    counts = keep.cumsum(-1, dtype=torch.int32)
    positions = torch.searchsorted(counts, rank.expand(h, repeats, m).contiguous())
    accepted = ids.gather(-1, positions)
    values = v[torch.arange(h, device=v.device)[:, None, None], accepted]
    means = torch.stack([values[:, :, :b].mean(-2) for b in budgets], dim=-2)
    stops = torch.stack([positions[:, :, b - 1] + 1 for b in budgets], dim=-1)
    return means, stops, ids.size(-1)


def expected_cost(z, bound):
    """Full-row oracle for auditing only. Returns log E[proposals per acceptance]."""
    return bound + math.log(z.size(-1)) - z.logsumexp(dim=-1)


def diagnostics(q, k, v, scale, bound, stats):
    """Independent full-row audits. No quantities here are used in sampling."""
    raw = dot(k, q)
    z = raw * scale[:, None]
    l2 = z.norm(dim=-1)
    if (l2 > 1 + 1e-10).any() or (z.abs().amax(-1) > bound).any():
        raise ValueError("Score or Cauchy bound violated")
    p = z.softmax(dim=-1)
    y = combine(p, v)
    mean = v.mean(dim=1)
    linear = taylor(q, stats, scale, k.size(1))
    direct = combine((1 + z) / (1 + z).sum(dim=1, keepdim=True), v)
    torch.testing.assert_close(linear, direct, rtol=1e-10, atol=1e-11)
    second = (p * v.square().sum(dim=-1)).sum(dim=-1)
    var = second - y.square().sum(-1)
    # Counterfactual on the identical projections at conventional temperature.
    native = raw / math.sqrt(k.size(-1))
    native_b = bound / (scale * math.sqrt(k.size(-1)))
    metrics = dict(
        scale=scale, l2=l2, max_abs=z.abs().amax(-1), cauchy=bound,
        tv_uniform=.5 * (p - 1 / k.size(1)).abs().sum(-1),
        y_norm=y.norm(dim=-1), value_rms=second.sqrt(), variance=var,
        mean_error=(mean - y).norm(dim=-1), taylor_error=(linear - y).norm(dim=-1),
        unit_cost=expected_cost(z, 1.).exp(), tight_cost=expected_cost(z, bound).exp(),
        native_best_cost=expected_cost(native, native.amax(-1)).exp(),
        native_cauchy_log10=expected_cost(native, native_b) / math.log(10),
    )
    return y, metrics
