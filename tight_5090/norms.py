"""Causal input and weight spectral-norm solvers for matched attention training."""
import math
import torch
from torch.nn import functional as F


def weight2(w, heads, spectral, rounds=14):
    """Common squared scale of the three projections. Iterate a normalized Gram matrix."""
    ws = w.reshape(3*heads, -1, w.size(-1))
    if not spectral:
        return ws.square().sum((-1, -2)).view(3, heads).amax(0)
    a = ws @ ws.transpose(-1, -2)
    factor = 1.
    total = 0.
    for i in range(rounds+1):
        magnitude = a.norm(dim=(-1,-2)).clamp_min(1e-24)
        total = total + factor*magnitude.log()
        if i < rounds:
            a = a/magnitude[:, None, None]
            a = a @ a
            factor *= .5
    return total.exp().view(3, heads).amax(0)


def input2(x, spectral, iterations=14):
    """Upper estimate for the squared spectral norm of every leading row block.

    A = X X^T, G_t = A[:t,:t]. The fourth trace moment of G_t is
    accumulated by expanding trace((X_prev^T X_prev + x_t x_t^T)^4).
    A Rayleigh vector v_t for each prefix is refined in parallel with
    triangular masking. Use a 2x2 comparison matrix to bound the remaining
    error, including when the vector has not converged.
    """
    if not spectral:
        return x.square().sum(-1).cumsum(-1)
    a = x @ x.transpose(-1, -2)
    l = a.tril(-1)
    diag = a.diagonal(dim1=1, dim2=2)
    b = l.square().sum(-1)
    y = l @ x
    c = y.square().sum(-1)
    d = (y @ x.transpose(-1,-2)).tril(-1).square().sum(-1)
    moment = (diag.pow(4) + 4*diag.square()*b + 2*b.square() + 4*diag*c + 4*d).cumsum(-1)
    m4 = moment.clamp_min(1e-32).sqrt().sqrt()
    # Every row uses only its leading principal block throughout.
    with torch.no_grad():
        v = torch.ones_like(a).tril()
        for _ in range(iterations):
            v = F.normalize((v @ a).tril(), dim=-1, eps=1e-20)
    av = (v @ a).tril()
    r = (av*v).sum(-1)
    residual2 = (av-r.unsqueeze(-1)*v).square().sum(-1)
    other = (moment-r.pow(4)).clamp_min(1e-16).sqrt().sqrt()
    # In the orthogonal complement, ||P G P|| <= (tr(G^4)-r^4)^(1/4).
    cap = .5*(r+other+((r-other).square()+4*residual2).clamp_min(1e-20).sqrt())
    return torch.minimum(m4, cap)


def scales(x, w, heads, law):
    x2 = input2(x, law[0]=="S")
    w2 = weight2(w, heads, law[1]=="S")
    return x2, w2


class Law:
    """Reusable intervention. Supply as the mode argument to the shared decoder."""
    def __init__(self, code, kind="softmax", probe=None):
        self.code, self.kind, self.probe = code, kind, probe
        if code.startswith("t"):
            self.frac = int(code[1:])/1000
        else:
            self.frac = None
            if code not in ("FF","FS","SF","SS"):
                raise ValueError(code)

    def __call__(self, x, w, q, k, v, count):
        with torch.autocast(x.device.type, enabled=False):
            q, k, v, x, w = (u.float() for u in (q,k,v,x,w))
            if self.frac is None:
                sx, sw = scales(x, w, q.size(1), self.code)
                s = (sx[:, None, :] * sw[None, :, None]).clamp_min(1e-12).reciprocal().unsqueeze(-1)
            else:
                s = torch.full_like(q[..., :1], self.frac/math.sqrt(q.size(-1)))
                sx = sw = None
            if self.probe is not None:
                self.probe(x, w, q, k, s, sx, sw)
            if self.kind == "softmax":
                return F.scaled_dot_product_attention(q*s, k, v, is_causal=True, scale=1.)
            if self.kind != "taylor":
                raise ValueError(self.kind)
            if self.frac is not None:
                # Positive extension identical to the Qwen fixed-temperature control.
                s = s / (s*q.norm(dim=-1, keepdim=True)*
                         k.norm(dim=-1, keepdim=True).cummax(-2).values/.999).clamp_min(1.)
            linear = ((q*s) @ k.transpose(-2, -1)).tril()
            num = v.cumsum(-2) + linear @ v
            den = count + linear.sum(-1, keepdim=True)
            return torch.where(count==1, v, num/den.clamp_min(1e-12))
