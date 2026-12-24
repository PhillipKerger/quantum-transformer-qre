"""Causal score-radius constraints, uniform subtraction and amplification."""
import sys

import torch
if __package__:
    from .design import ROOT, SHAPES, RADII, ESCAPE
else:
    from design import ROOT, SHAPES, RADII, ESCAPE
# Keep the study itself first so test discovery finds its own report module.
sys.path[1:1] = [str(ROOT),str(ROOT/"training_5090")]
from decoder import Decoder
from tight_5090.norms import scales


def build(task, shape, code):
    model = Decoder(task, SHAPES.get(shape))
    if code in ESCAPE:
        # Flat vector is in the optimizer's no-decay group. No extra random draws.
        model.log_gain = torch.nn.Parameter(torch.zeros(len(model.layers)*model.layers[0].heads))
    return model


def centered(z, count, linear):
    """Weights minus the uniform distribution, avoiding subtraction of two rounded means.

    z is zero outside the visible prefix. Singleton corrections are always zero.
    """
    r = z if linear else z.expm1()
    total = r.sum(-1,keepdim=True)
    den = torch.where(count==1, 1., count+total)
    return (r-total/count).tril()/den


def guard_linear(z):
    # Rescale the whole row to ensure positive weights when R > 1.
    return z/(-z.amin(-1,keepdim=True)/.999).clamp_min(1.)


class Law:
    """All raw scores and reductions use FP32 at minimum. No future norms."""
    def __init__(self,code,kind="exact",noise=0.,generator=None,probe=None):
        if code not in (*RADII,*ESCAPE,"FF","SS","standard","mean"):
            raise ValueError(code)
        if kind not in ("exact","taylor","mean","naive"):
            raise ValueError(kind)
        self.code, self.kind, self.noise = code, kind, noise
        self.generator, self.probe = generator, probe
        self.base = code.removesuffix("center").removesuffix("gain").removesuffix("diff")
        self.diff = code.endswith("diff")
        self.power = 2 if self.diff or code.endswith("gain") else 0
        self.subtract = code in ESCAPE

    def bind(self,model):
        if self.subtract:
            self.log_gain = model.log_gain
            self.index = {id(layer.qkv.weight):i for i,layer in enumerate(model.layers)}
        return self

    def __call__(self,x,w,q,k,v,count):
        h = q.size(1)
        dtype = torch.float64 if q.dtype==torch.float64 else torch.float32
        with torch.autocast(x.device.type, enabled=False):
            q,k,v,count = (u.to(dtype) for u in (q,k,v,count))
            n = q.size(2)
            if self.kind == "mean" or self.code == "mean":
                # Replacing both terms by uniform makes their difference zero.
                return torch.zeros_like(v) if self.subtract else v.cumsum(2)/count
            raw = (q @ k.transpose(-1,-2)).tril()
            if self.base in RADII:
                z = raw*(RADII[self.base]/raw.norm(dim=-1,keepdim=True).clamp_min(1e-12))
            elif self.base == "standard":
                z = raw*(q.size(-1)**-.5)
            else:
                sx,sw = scales(x.to(dtype), w.to(dtype), h, self.base)
                z = raw/(sx[:,None,:,None]*sw[None,:,None,None]).clamp_min(1e-12)
            linear = self.kind == "taylor"
            if linear and (self.base=="standard" or RADII.get(self.base,0)>1):
                z = guard_linear(z)
            if self.subtract:
                mult = self.log_gain.view(-1,h)[self.index[id(w)]].exp()[None,:,None,None]
                gain = mult*count.pow(self.power) if self.power else mult
                if self.kind=="naive":
                    mask = torch.ones(n,n,device=q.device,dtype=torch.bool).triu(1)
                    p = z.masked_fill(mask,-torch.inf).softmax(-1)
                    a = p @ v
                    ref = p.roll(1,1) @ v if self.diff else v.cumsum(2)/count
                    out = a-ref
                else:
                    correction = centered(z,count,linear)
                    if self.diff:
                        correction = correction-correction.roll(1,1)
                    out = correction @ v
            elif linear:
                gain = 1.
                out = v.cumsum(2)/count + centered(z,count,True) @ v
            else:
                gain = 1.
                mask = torch.ones(n,n,device=q.device,dtype=torch.bool).triu(1)
                out = z.masked_fill(mask,-torch.inf).softmax(-1) @ v
            if self.probe is not None:
                self.probe(z,out,v,gain)
            if self.noise:
                rms = (v.square().mean(-1,True).cumsum(-2)/count).sqrt()
                eta = torch.randn(out.shape,device=q.device,dtype=dtype,generator=self.generator)
                out = out + self.noise*rms*eta
            return out*gain
