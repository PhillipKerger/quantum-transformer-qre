"""Recheck one complete held-out trajectory per model with CPU FP64 eigensolves."""
import numpy as np
import torch
import torch.nn.functional as F

from norms import Law


def reference(x, w, h, code):
    # One sequence, all prefixes. Use leading principal blocks of XX'.
    u = x[0].double().cpu().numpy()
    if code[0] == "S":
        gram = u @ u.T
        sx = np.array([np.linalg.eigvalsh(gram[:i,:i])[-1] for i in range(1,len(u)+1)])
    else:
        sx = (u*u).sum(1).cumsum()
    mat = w.double().cpu().numpy().reshape(3,h,-1,u.shape[-1])
    if code[1] == "S":
        sw = np.linalg.eigvalsh(mat @ mat.swapaxes(-1,-2))[...,-1].max(0)
    else:
        sw = (mat*mat).sum((-1,-2)).max(0)
    return sx, sw


def check(model, mode, ids):
    """Compare squared norms along the observed path and replay with exact scales."""
    inputs, weights = [], []

    def log(x, w, q, k, scale, sx, sw):
        a,b = reference(x,w,q.size(1),mode)
        inputs.append(sx[0].double().cpu().numpy()/a - 1)
        weights.append(sw.double().cpu().numpy()/b - 1)

    def exact(x, w, q, k, v, count):
        # A fresh eigensolve on this path, including changes to all previous layers.
        a,b = reference(x,w,q.size(1),mode)
        s = torch.as_tensor(1/(a[None]*b[:,None]), device=q.device, dtype=q.dtype)
        return F.scaled_dot_product_attention(q*s[None,:,:,None], k, v,
                                              is_causal=True, scale=1.)

    fast = model(ids, Law(mode, probe=log)).double().softmax(-1)
    truth = model(ids, exact).double().softmax(-1)
    tv = (fast-truth).abs().sum(-1)/2
    result = dict(input2_error=np.stack(inputs), weight2_error=np.stack(weights),
                  exact_swap_tv=tv.cpu().numpy())
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ArithmeticError("Nonfinite spectral test")
    if min(np.min(inputs), np.min(weights)) < -1e-4:
        raise ArithmeticError("Spectral estimates undershot by more than 0.01%")
    return result
