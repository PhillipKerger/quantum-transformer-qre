"""Small explicit FP64 row checks independent of running sums and fused attention."""
import torch
if __package__:
    from .attention import Attention
else:
    from attention import Attention


def dense(q, k, v, mode, kind, native, window):
    """Independent FP64 causal row construction including local Frobenius scales."""
    n = q.size(-2)
    copies = q.size(1)//k.size(1)
    q = q.double()
    k, v = [x.double().repeat_interleave(copies, 1) for x in (k, v)]
    t = torch.arange(n, device=q.device)
    mask = t[:, None] >= t[None, :]
    if window is not None:
        mask &= t[:, None]-t[None, :] < window
    visible = mask.double()
    qa = visible @ q.square().sum(-1, keepdim=True)
    ka = visible @ k.square().sum(-1, keepdim=True)
    alpha = (qa*ka).sqrt()
    if mode.startswith("t"):
        s = torch.full_like(alpha, int(mode[1:]) / 1000 * native)
    elif mode == "native":
        s = torch.full_like(alpha, native)
    elif mode == "norm":
        s = alpha.reciprocal()
    else:
        s = (alpha*native).pow(int(mode[3:])/100)/alpha
    z = (q @ k.transpose(-2, -1))*s
    if kind == "exact":
        w = z.masked_fill(~mask, -torch.inf).softmax(-1)
    elif kind == "mean":
        w = visible/visible.sum(-1, keepdim=True)
    else:
        maxk = (k.norm(dim=-1)[:, :, None, :]*visible).amax(-1, keepdim=True)
        c = torch.ones_like(s) if mode == "norm" else (
            s*q.norm(dim=-1, keepdim=True)*maxk/.999).clamp_min(1.)
        w = (1+z/c)*visible
        w /= w.sum(-1, keepdim=True)
    return (w @ v).transpose(1, 2).float(), w, z


class Dense(Attention):
    """Gemma 4 provides the native scale and shared K/V tensors at this point."""
    def __call__(self, module, query, key, value, attention_mask, scaling, sliding_window=None, **kw):
        if (attention_mask is not None or query.size(-2) != key.size(-2)
                or not module.is_causal or module.training or module.sliding_window != sliding_window):
            raise ValueError("Dense reference expects unpadded causal prefill")
        self.calls += 1
        return dense(query, key, value, self.mode, self.kind, scaling, sliding_window)[0], None
