"""Packed greedy and on-policy sampling study, independent of prompt material."""
from time import perf_counter
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from .cache import KINDS, PATHS, PackedAttention

# Values refer to alternate laws by the order KINDS[1:].
METRICS = ("greedy_match", "tv", "kl", "log_accept", "sample_top1_match", "log_ratio")


class FullLookup(nn.Module):
    """Preserve *all* official Gemma per-layer rows without doubling table size."""
    def __init__(self, weight, scale):
        super().__init__()
        if weight.dtype != torch.bfloat16 or scale.dtype != torch.float32:
            raise ValueError("Expected the checkpoint's BF16 rows and FP32 scaling")
        self.register_buffer("weight", weight)
        self.register_buffer("scale", scale)

    def forward(self, ids):
        return F.embedding(ids, self.weight).float() * self.scale


def backend(family):
    if family == "qwen":
        from qwen_5090.scale import model
        from transformers.models.qwen3 import modeling_qwen3 as hf
    elif family == "gemma":
        from gemma_5090 import model
        from transformers.models.gemma4 import modeling_gemma4 as hf
    else:
        raise ValueError(family)
    return model, hf


def load(api, family, cache):
    if family == "qwen":
        return api.load(cache)
    from safetensors import safe_open

    model = api.load(cache)
    table = model.model.embed_tokens_per_layer
    path = cache / "gemma4" / "model.safetensors"
    with safe_open(str(path), framework="pt", device="cpu") as f:
        weight = f.get_tensor("model.language_model.embed_tokens_per_layer.weight")
        if weight.shape != (model.config.vocab_size, table.embedding_dim):
            raise ValueError("Every possible output needs a per-layer embedding")
        # Replace the compact lookup (valid only for the earlier teacher-forced
        # study) before *any* forward. No arithmetic until promotion to FP32.
        model.model.embed_tokens_per_layer = FullLookup(
            weight.to(table.weight.device), table.embed_scale).eval()
    return model


def prefill(model, api, prompts, capacity, microbatch):
    n = prompts.size(1)
    windows = [getattr(layer.self_attn, "sliding_window", None) for layer in model.model.layers]
    cache = PackedAttention(n, capacity, windows, prompts.device)
    lp = []
    for kind in KINDS:
        past, parts = [], []
        for ids in prompts.split(microbatch):
            hook = api.Attention("norm", kind, cache=True)
            parts.append(api.forward(model, ids, hook, count=1)[0][:, 0])
            past.append(hook.past)
        cache.ingest(kind, past)
        lp.append(torch.cat(parts))
    # Before the first generated token, the two paths have identical inputs.
    return cache, torch.stack(lp).unsqueeze(1).expand(-1, 2, -1, -1)


def predict(model, cache, ids):
    before = cache.calls
    pos = cache.begin()
    h = model.model(ids.view(-1, 1), position_ids=pos, use_cache=False,
                    attention_mask={"full_attention": None, "sliding_attention": None}
                    ).last_hidden_state
    if cache.calls - before != model.config.num_hidden_layers:
        raise RuntimeError("Missing packed attention calls")
    z = model.lm_head(h[:, 0])
    cap = getattr(model.config, "final_logit_softcapping", None)
    if cap is not None:
        z = torch.tanh(z / cap) * cap
    cache.index.add_(1)
    return z.double().log_softmax(-1).view(*ids.shape, -1)


def compare(lp, uniform):
    """Next inputs and observables. All scoring is on the full vocabulary."""
    greedy = lp[:, 0].argmax(-1)
    agree = greedy[1:] == greedy[0]
    ref, alt = lp[0, 1], lp[1:, 1]
    p = ref.exp()
    # One independent U[0,1) per prompt/step, no truncation or EOS stopping.
    x = torch.searchsorted(p.cumsum(-1), uniform.unsqueeze(-1), right=True)
    x.clamp_max_(p.size(-1) - 1)
    sample = x.squeeze(-1).expand_as(greedy)
    tv = (p - alt.exp()).abs_().sum(-1) * .5
    kl = ((ref - alt) * p).sum(-1)
    logq = lp[:, 1].gather(-1, sample.unsqueeze(-1)).squeeze(-1)
    log_ratio = logq[1:] - logq[0]
    log_accept = log_ratio.clamp_max(0)
    top1 = alt.argmax(-1) == ref.argmax(-1)
    inputs = torch.stack((greedy, sample), dim=1)
    stats = torch.stack((agree, tv, kl, log_accept, top1, log_ratio), dim=-1)
    return inputs, stats


def parity(model, api, prompt, path, checks):
    """Compare tracked rows with independent, full causal recomputation."""
    results = []
    for end, cached in checks:
        # cached [positions, law, path, vocabulary], end is the number of
        # predictions. Fresh prefill sees only the first end - 1 generated IDs.
        width = len(cached)
        for i, kind in enumerate(KINDS):
            for j, role in enumerate(PATHS):
                ids = torch.cat((prompt, path[:end-1, i, j]))[None]
                ref = api.forward(model, ids, api.Attention("norm", kind), count=width)[0][0]
                lp = cached[:, i, j]
                tv = .5 * (lp.exp() - ref.exp()).abs().sum(-1)
                results.append(dict(law=kind, path=role, first=end-width+1, last=end,
                                    max_tv=tv.max().item(), mean_tv=tv.mean().item(),
                                    max_logp=(lp-ref).abs().max().item(),
                                    flips=int((lp.argmax(-1) != ref.argmax(-1)).sum())))
    if not all(r["max_tv"] <= .001 for r in results):
        raise RuntimeError(f"Cache parity failed {results}")
    return results


@torch.inference_mode()
def rollout(model, api, hf, prompts, uniforms, capacity, microbatch=1,
            graph=True, verify=False):
    """Decode a whole prompt batch, replaying in-place cache updates if requested."""
    steps, b = uniforms.shape
    if (prompts.size(0) != b or not 10 <= steps <= capacity or microbatch < 1
            or uniforms.dtype != torch.double or (graph and not prompts.is_cuda)):
        raise ValueError("Invalid batch, precision, horizon, microbatch or graph device")
    device = prompts.device

    def now():
        if prompts.is_cuda:
            torch.cuda.synchronize()
        return perf_counter()

    start = now()
    cache, lp = prefill(model, api, prompts, capacity, microbatch)
    ids = torch.empty((3, 2, b), dtype=torch.long, device=device)
    tokens = ids.new_empty((steps, *ids.shape))
    records = lp.new_empty((steps, 2, b, len(METRICS)))
    # Check eight early cached positions, and eight final positions after
    # any full ring rotations. Scope is the first prompt at this length.
    ends = sorted({10, steps}) if verify else []
    checks = [(end, lp.new_empty((8, 3, 2, lp.size(-1)))) for end in ends]
    ready = now()

    def record(t, logp):
        nxt, stats = compare(logp, uniforms[t])
        ids.copy_(nxt)
        tokens[t].copy_(nxt)
        records[t].copy_(stats)
        for end, block in checks:
            if end - 8 <= t < end:
                block[t-end+8].copy_(logp[:, :, 0])

    record(0, lp)
    del lp
    with patch.object(hf, "eager_attention_forward", cache):
        # Warm the real decoder before capture. CUDA records operations without
        # executing them, so the next replay consumes exactly the third token.
        for t in (1, 2):
            record(t, predict(model, cache, ids))
        if graph:
            replay = torch.cuda.CUDAGraph()
            with torch.cuda.graph(replay, stream=torch.cuda.current_stream()):
                captured = predict(model, cache, ids)
        warm = now()
        for t in range(3, steps):
            if graph:
                replay.replay()
                record(t, captured)
            else:
                record(t, predict(model, cache, ids))
    done = now()
    if cache.index.item() != steps - 1:
        raise RuntimeError("Wrong number of cache updates")
    timing = dict(prefill_s=ready-start, warmup_s=warm-ready, decode_s=done-warm,
                  timed_steps=steps-3)
    if prompts.is_cuda:
        timing.update(peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
                      reserved_GiB=torch.cuda.max_memory_reserved() / 2**30)
    if graph:
        del replay, captured
    del cache
    if not torch.isfinite(records).all():
        raise RuntimeError("Nonfinite statistics")
    numerical = parity(model, api, prompts[0], tokens[:, :, :, 0], checks) if verify else []
    timing["check_s"] = now() - done
    # Distinct greedy tokens measure repetition without exporting any token IDs.
    sorted_ids = tokens[:, :, 0].sort(dim=0).values
    distinct = 1 + (sorted_ids[1:] != sorted_ids[:-1]).sum(dim=0)
    return records.cpu().numpy(), distinct.cpu().numpy(), timing, numerical
