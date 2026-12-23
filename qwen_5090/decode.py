"""Phase 11D/12 final-token intervention for eager Qwen3 (Transformers 4.53.3)."""
import math
from unittest.mock import patch

import numpy as np
import torch
from transformers import DynamicCache
from transformers.models.qwen3 import modeling_qwen3 as qwen

NATIVE = qwen.eager_attention_forward
FIELDS = ["range", "maximum", "logZ", "U", "Npmax", "logG", "gap"]


def diagnostics(q, k, p, validation):
    """Scaled post-RoPE queries and repeated keys, [batch, query head, ...]."""
    n = k.size(-2)
    k = k.double()
    k = k - k[:, :, :7*n//8].mean(-2, keepdim=True)
    z = (k @ q.unsqueeze(-1)).squeeze(-1)
    hi, lz = z.amax(-1), z.logsumexp(-1)
    u = q.norm(dim=-1) * k.norm(dim=-1).amax(-1)
    if validation:
        # Coordinate extrema are computed separately in each 16-key block.
        blocks, r = k.unflatten(-2, (16, 16)), q.unsqueeze(-2)
        box = (torch.where(r >= 0, blocks.amax(-2), blocks.amin(-2)) * r).sum(-1).amax(-1)
        return torch.stack((u-lz, torch.minimum(u, box)-lz, hi-lz), -1)
    mass = p.double()
    mass /= mass.sum(-1, keepdim=True)
    gap = (mass - z.softmax(-1)).abs().sum(-1) * .5
    return torch.stack((hi-z.amin(-1), hi, lz, u, n*(hi-lz).exp(),
                        math.log(n)+u-lz, gap), -1)


class Intervention:
    """Observe native rows or replace the last attention average at every layer."""
    def __init__(self, n, validation, shots=0, seed=None):
        self.n, self.validation, self.shots = n, validation, shots
        self.rng = np.random.default_rng(seed)
        self.layers = 0
        self.rows = []

    def __call__(self, module, query, key, value, attention_mask, scaling, dropout=0., **kw):
        if (module.training or dropout or query.size(-2) != 1 or key.size(-2) != self.n
                or module.layer_idx != self.layers or kw.get("sliding_window") is not None):
            raise RuntimeError("Expected one unpadded cached decoding position in layer order")
        self.layers += 1
        # Preserve Q/K normalization, rotary embeddings, masks and native FP32 softmax.
        out, p = NATIVE(module, query, key, value, attention_mask, scaling, dropout, **kw)
        if not self.shots:
            k = qwen.repeat_kv(key, module.num_key_value_groups)
            self.rows.append(diagnostics(query[:, :, 0].double() * scaling,
                                         k, p[:, :, 0], self.validation))
            return out, p
        # Same NumPy multinomial and draw order as Phase11D/src/experiment.py.
        # Each query head has its own draw even when it shares a KV head.
        prob = p.double().cpu().numpy()
        prob /= prob.sum(-1, keepdims=True)
        counts = self.rng.multinomial(self.shots, prob)
        freq = torch.as_tensor(counts, dtype=p.dtype, device=p.device) / self.shots
        v = qwen.repeat_kv(value, module.num_key_value_groups)
        return (freq @ v).transpose(1, 2).contiguous(), freq


@torch.inference_mode()
def decode_batch(model, ids, targets, offset, validation, check_full=False):
    """Return paired outcomes, native row diagnostics and fidelity checks."""
    n = ids.shape[1]
    seed, grid = (20261226, (435,)) if validation else (20261224, (64, 435, 15625))
    pairs = model.model(ids[:, :-1], use_cache=True).past_key_values.to_legacy_cache()

    def forward():
        # DynamicCache.update concatenates, leaving the original prefix untouched.
        cache = DynamicCache.from_legacy_cache(pairs)
        logits = model(ids[:, -1:], past_key_values=cache, use_cache=True).logits[:, -1]
        return logits.double().log_softmax(-1)

    def intervene(hook):
        with patch.object(qwen, "eager_attention_forward", hook):
            result = forward()
        if hook.layers != len(pairs):
            raise RuntimeError("Qwen did not call the eager hook in every layer")
        return result

    ref = forward()
    capture = Intervention(n, validation)
    error = (intervene(capture) - ref).abs().max().item()
    if not error < 5e-4:
        raise ValueError(f"Native cached replay failed: {error}")
    full_tv = None
    if check_full:
        full = model(ids, use_cache=False, logits_to_keep=1).logits[:, -1].double().softmax(-1)
        full_tv = (.5 * (full - ref.exp()).abs().sum(-1)).max().item()
    rows = torch.stack(capture.rows, 1).cpu().numpy()
    slack = rows[..., 1]-rows[..., 2] if validation else rows[..., 3]-rows[..., 1]
    if not np.isfinite(rows).all() or slack.min() < -1e-8:
        raise ValueError("Nonfinite row or invalid upper bound")
    i = torch.arange(len(ids), device=ids.device)
    trials = [torch.stack((-ref[i, targets], ref.new_zeros(len(i)), ref.new_ones(len(i))), -1)]
    for k in grid:
        for r in range(2):
            alt = intervene(Intervention(n, validation, k, [seed, 3, n, offset, k, r]))
            trials.append(torch.stack((ref[i, targets] - alt[i, targets],
                                       .5 * (alt.exp() - ref.exp()).abs().sum(-1),
                                       (alt.argmax(-1) == ref.argmax(-1)).double()), -1))
    quality = torch.stack(trials, 1).cpu().numpy()
    if not np.isfinite(quality).all():
        raise ValueError("Nonfinite predictions")
    return quality, rows, error, full_tv
