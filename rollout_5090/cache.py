"""Single-token, fixed-allocation caches for three FP32 laws and two paths.

Each forward packs six prompt batches (law, path, prompt) into the leading
dimension. The two paths are greedy free generation and a shared sampled
continuation. Only global exact KV uses a shared, immutable prompt prefix.
"""
import torch

KINDS = ("exact", "linear", "mean")
PATHS = ("greedy", "sample")


def _merge(parts):
    """Join a per-layer tuple of tensors from multiple prefill microbatches."""
    first = parts[0]
    if isinstance(first, tuple):
        return tuple(_merge(items) for items in zip(*parts, strict=True))
    if isinstance(first, torch.Tensor):
        return torch.cat(parts).contiguous()
    if not all(p == first for p in parts):
        raise ValueError("Mismatched prefill states")
    return first


def _duplicate(x):
    return torch.cat((x, x)).contiguous()


def _roll(history, slot, new):
    old = history.index_select(2, slot)
    history.index_copy_(2, slot, new)
    return old


class Layer:
    def __init__(self, kind, pair, n, window, capacity):
        if window is not None and n < window:
            raise ValueError("Rolling histories require a full window at prefill")
        prior, state = pair
        self.kind, self.window = kind, window
        if kind != "mean":
            self.q2, self.k2 = map(_duplicate, prior[:2])
        if kind == "exact":
            if window is None:
                self.prefix_k, self.prefix_v = state
                b, g, t, d = self.prefix_k.shape
                if t != n:
                    raise ValueError("Wrong KV prefix length")
                # Future slots must be finite even when their attention is zero.
                self.k, self.v = (x.new_zeros((2*b, g, capacity, d)) for x in state)
            else:
                self.k, self.v = map(_duplicate, state)
            return
        if window is not None:
            state, k, v = state
            self.v = _duplicate(v)
            if kind == "linear":
                self.k = _duplicate(k)
        count, sv, sk, kv = state
        if count != (window or n):
            raise ValueError("Wrong prefix count")
        self.sv = _duplicate(sv)
        if kind == "linear":
            self.sk, self.kv = _duplicate(sk), _duplicate(kv)

    def _scale(self, q, k, slot, group):
        qq = q.square().sum(-1, keepdim=True)
        kk = k.square().sum(-1, keepdim=True)
        if self.window is None:
            qa, ka = self.q2.add_(qq), self.k2.add_(kk)
        else:
            self.q2.index_copy_(2, slot, qq)
            self.k2.index_copy_(2, slot, kk)
            qa, ka = self.q2.sum(2, True), self.k2.sum(2, True)
        return (qa * ka.repeat_interleave(group, 1)).clamp_min_(1e-30).sqrt_().reciprocal_()

    def _exact(self, q, k, v, slot, future):
        # Group query heads around each KV head. No repetition of the KV history.
        self.k.index_copy_(2, slot, k)
        self.v.index_copy_(2, slot, v)
        scores = q @ self.k.transpose(-2, -1)
        if self.window is not None:
            return scores.softmax(-1) @ self.v
        scores.masked_fill_(future, -torch.inf)
        rows, g, r, d = q.shape
        b = rows // 2
        # The first b rows are greedy and the last b are sampled. Both paths
        # read the same prefix and independent extensions of their own.
        def share(x):
            return x.view(2, b, g, r, -1).permute(1, 2, 0, 3, 4).flatten(2, 3)

        def separate(x):
            return x.view(b, g, 2, r, -1).permute(2, 0, 1, 3, 4).reshape(rows, g, r, -1)

        prefix = separate(share(q) @ self.prefix_k.transpose(-2, -1))
        weights = torch.cat((prefix, scores), dim=-1).softmax(-1)
        start, tail = weights.split((prefix.size(-1), scores.size(-1)), dim=-1)
        return separate(share(start) @ self.prefix_v) + tail @ self.v

    def step(self, q, k, v, index, count, future, local_slot):
        """Consume one fresh post-rotary triplet per path, including its own key."""
        rows, h, _, d = q.shape
        g = k.size(1)
        group = h // g
        slot = index if self.window is None else local_slot
        if self.kind != "mean":
            scale = self._scale(q, k, slot, group)
            if self.kind == "exact":
                query = (q * scale).reshape(rows, g, group, d)
                return self._exact(query, k, v, slot, future).reshape_as(q)
        if self.window is not None:
            count = self.window
            old_v = _roll(self.v, slot, v)
            self.sv.sub_(old_v)
            if self.kind == "linear":
                old_k = _roll(self.k, slot, k)
                self.sk.sub_(old_k)
                self.kv.addcmul_(old_k.transpose(-2, -1), old_v, value=-1)
        self.sv.add_(v)
        if self.kind == "mean":
            return (self.sv / count).repeat_interleave(group, dim=1)
        self.sk.add_(k)
        self.kv.addcmul_(k.transpose(-2, -1), v)
        a = scale.reshape(rows, g, group, 1)
        query = q.reshape(rows, g, group, d)
        denom = (query * self.sk).sum(-1, keepdim=True).mul_(a).add_(count)
        out = (query @ self.kv).mul_(a).add_(self.sv).div_(denom)
        return out.reshape_as(q)


class PackedAttention:
    """Eager attention hook compatible with both models and CUDA graph replay."""
    def __init__(self, n, capacity, windows, device):
        self.n, self.capacity, self.windows = n, capacity, windows
        self.layers = [[] for _ in windows]
        self.positions = torch.arange(capacity, device=device)
        self.index = torch.zeros(1, dtype=torch.long, device=device)
        self.calls = 0
        local = set(windows) - {None}
        if len(local) > 1:
            raise ValueError("Expected a single sliding window size or none")
        self.window = next(iter(local), None)

    def ingest(self, kind, microbatches):
        # Transfer layer by layer to avoid doubling a full prefill's memory.
        for i, window in enumerate(self.windows):
            if KINDS[len(self.layers[i])] != kind:
                raise ValueError("Mismatched packed order")
            pair = _merge([past.pop(i) for past in microbatches])
            self.layers[i].append(Layer(kind, pair, self.n, window, self.capacity))

    def begin(self):
        self.future = self.positions > self.index
        self.count = (self.index + self.n + 1).float()
        self.slot = None if self.window is None else self.index.remainder(self.window)
        return (self.index + self.n).view(1, 1)

    def __call__(self, module, query, key, value, attention_mask, scaling, dropout=0.,
                 sliding_window=None, softcap=None, **kw):
        i = module.layer_idx
        if (module.training or attention_mask is not None or dropout or softcap is not None
                or sliding_window != self.windows[i] or query.size(0) % 6
                or any(t.dtype != torch.float32 or t.size(2) != 1 for t in (query, key, value))
                or i != self.calls % len(self.layers)):
            raise RuntimeError("Unexpected single-token attention call")
        self.calls += 1
        out = [layer.step(q, k, v, self.index, self.count, self.future, self.slot)
               for layer, q, k, v in zip(self.layers[i], query.chunk(3), key.chunk(3),
                                         value.chunk(3), strict=True)]
        return torch.cat(out).transpose(1, 2).contiguous(), None
