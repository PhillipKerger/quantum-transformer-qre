"""Independent validation-book checks and batch-one cache benchmarks on the same GPU."""
import argparse
import csv
import json
from pathlib import Path
import random
from time import perf_counter

import torch

if __package__:
    from .capture import verify_books
    from .model import ROOT, load, forward
    from .attention import Attention
    from .design import LENGTHS
else:
    from capture import verify_books
    from model import ROOT, load, forward
    from attention import Attention
    from design import LENGTHS

STEPS = 8
KINDS = ("exact", "mean", "linear")


class Dense(Attention):
    """Explicit reference at short lengths, independent of fused kernels and prefix scans."""
    def __call__(self, module, query, key, value, attention_mask, scaling, **kw):
        self.calls += 1
        n = query.size(-2)
        groups = module.num_key_value_groups
        k = key.repeat_interleave(groups, 1).double()
        v = value.repeat_interleave(groups, 1).double()
        q = query.double()
        qnorm = q.square().sum(-1).cumsum(-1).sqrt()
        knorm = k.square().sum(-1).cumsum(-1).sqrt()
        z = (q @ k.transpose(-2, -1)) / (qnorm * knorm).unsqueeze(-1)
        mask = torch.ones(n, n, dtype=torch.bool, device=q.device).triu(1)
        if self.kind == "exact":
            prob = z.masked_fill(mask, -torch.inf).softmax(-1)
        else:
            w = torch.ones_like(z) if self.kind == "mean" else 1 + z
            w.masked_fill_(mask, 0.)
            prob = w / w.sum(-1, keepdim=True)
        return (prob @ v).float().transpose(1, 2).contiguous(), None


def tv(lp, ref):
    return (lp.exp()-ref.exp()).abs().sum(-1)/2


def validate(model, ids):
    """Check all 16 predictions against stock HF or explicit FP64 attention."""
    out = []
    for kind in ("native", *KINDS):
        if kind == "native":
            h = model.model(ids, use_cache=False).last_hidden_state
            ref = model.lm_head(h[:, -16:]).double().log_softmax(-1)
            hook = Attention("native")
        else:
            ref, h = forward(model, ids, Dense("norm", kind))
            hook = Attention("norm", kind)
        lp, obs = forward(model, ids, hook)
        gap = tv(lp, ref)
        if not torch.isfinite(gap).all() or gap.max() > .001:
            raise ValueError(f"Reference TV outside tolerance for {kind}: {gap}")
        out.append(dict(kind=kind, n=ids.size(1), mean_tv=gap.mean().item(),
                        max_tv=gap.max().item(), match=(lp.argmax(-1)==ref.argmax(-1)).sum().item(),
                        targets=gap.numel(), hidden_norm_ratio=((obs-h).norm()/h.norm()).item()))
    return out


def bytes_in_cache(obj):
    def tensors(x):
        if isinstance(x, torch.Tensor):
            yield x.untyped_storage()
        elif isinstance(x, (dict, tuple, list)):
            for v in (x.values() if isinstance(x, dict) else x):
                yield from tensors(v)
    return sum({s.data_ptr(): s.nbytes() for s in tensors(obj)}.values())


def timed(model, ids, kind, hook_type=Attention, run=forward):
    n = ids.size(1)
    hook = hook_type("norm", kind, cache=True)
    split = n-STEPS
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tic = perf_counter()
    lp = [run(model, ids[:, :split], hook, count=1)[0]]
    torch.cuda.synchronize()
    mid = perf_counter()
    peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    for i in range(split, n):
        lp.append(run(model, ids[:, i:i+1], hook, offset=i, count=1)[0])
    torch.cuda.synchronize()
    end = perf_counter()
    results = dict(n=n, kind=kind, prefill_tokens=split, steps=STEPS,
                   prefill_s=mid-tic, step_ms=1e3*(end-mid)/STEPS,
                   peak_prefill_gib=peak/2**30,
                   peak_decode_gib=torch.cuda.max_memory_allocated()/2**30,
                   cache_mib=bytes_in_cache(hook.past)/2**20)
    hook.past.clear()
    return results, torch.cat(lp, 1)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT/"tmp")
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    val, _ = verify_books(args.cache, "validation")
    model = load(args.cache)
    ids = torch.as_tensor(val[:, :-1], device="cuda", dtype=torch.long)
    checks = validate(model, ids[:, -256:])
    print("Reference checks", checks, flush=True)
    for kind in KINDS:
        timed(model, ids[:1, -256:], kind)
    rng = random.Random(20261223)
    records = []
    for n in LENGTHS:
        prompt = ids[:1, -n:]
        refs = {k: forward(model, prompt, Attention("norm", k), count=STEPS+1)[0]
                for k in KINDS}
        for trial in range(3):
            for kind in rng.sample(KINDS, len(KINDS)):
                results, lp = timed(model, prompt, kind)
                gap = tv(lp, refs[kind])
                if not torch.isfinite(gap).all() or gap.max() > .001:
                    raise ValueError(f"Cache TV outside tolerance at {kind} {n}: {gap}")
                results.update(trial=trial, max_tv=gap.max().item(), mean_tv=gap.mean().item())
                records.append(results)
        print(n, "max cache TV", max(r["max_tv"] for r in records if r["n"] == n),
              "elapsed", round(perf_counter()-start, 1), flush=True)
    with (args.results/"benchmark.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    (args.results/"validation.json").write_text(
        json.dumps(dict(seconds=perf_counter()-start, checks=checks), indent=2)+"\n")


if __name__ == "__main__":
    main()
