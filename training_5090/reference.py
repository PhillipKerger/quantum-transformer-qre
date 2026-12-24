"""Independent FP64 decoder for short held-out checks on CPU or CUDA."""
import math

import torch


def _norm(x, layer):
    centered = x - x.mean(-1, keepdim=True)
    sigma = (centered.square().mean(-1, keepdim=True) + layer.eps).sqrt()
    return (centered / sigma) * layer.weight.double() + layer.bias.double()


def _attention(x, layer, mode, future):
    batch, length, width = x.shape
    heads = layer.heads
    d = width // heads
    weights = layer.qkv.weight.double().chunk(3)
    q, k, v = [(x @ w.T).view(batch, length, heads, d).transpose(1, 2)
               for w in weights]
    if mode == "mean":
        # Materialize the full lower-triangular pooling matrix.
        prob = (~future).double()
        prob = prob / prob.sum(-1, keepdim=True)
    else:
        scores = q @ k.transpose(-2, -1)
        if mode == "standard":
            scores /= math.sqrt(d)
        elif mode == "projected":
            qnorm, knorm = [a.square().sum(-1).cumsum(-1).sqrt() for a in (q, k)]
            scores /= (qnorm * knorm).clamp_min(1e-12).unsqueeze(-1)
        elif mode in ("guo", "taylor"):
            norms = [w.view(heads, d, width).norm(dim=(1, 2)) for w in weights]
            alpha_w = torch.stack(norms).amax(0)
            alpha_s2 = x.square().sum(-1).cumsum(-1)
            denom = alpha_s2[:, None, :] * alpha_w.square()[None, :, None]
            scores /= denom.clamp_min(1e-12).unsqueeze(-1)
        else:
            raise ValueError(mode)
        if mode == "taylor":
            weights = (1 + scores).masked_fill_(future, 0.)
            weights[:, :, 0, 0] = 1.  # singleton row, including zero mass
            prob = weights / weights.sum(-1, keepdim=True)
        else:
            prob = scores.masked_fill_(future, -torch.inf).softmax(-1)
    return (prob @ v).transpose(1, 2).reshape(batch, length, width)


@torch.no_grad()
def dense(model, ids, mode):
    """Return FP64 logits without modifying the FP32 model or its state."""
    length = ids.shape[1]
    future = torch.ones(length, length, dtype=torch.bool, device=ids.device).triu_(1)
    x = model.token.weight[ids].double()
    if model.task == "paired":
        x[:, 2::4] += x[:, 1::4]
    x += model.pos[:length].double()
    for layer in model.layers:
        a = _attention(_norm(x, layer.ln1), layer, mode, future)
        x += a @ layer.out.weight.double().T
        u = _norm(x, layer.ln2) @ layer.up.weight.double().T
        gelu = .5 * u * (1 + torch.tanh(math.sqrt(2 / math.pi) * (u + .044715 * u**3)))
        x += gelu @ layer.down.weight.double().T
    return _norm(x if model.lm else x[:, -1], model.norm) @ model.readout.weight.double().T
