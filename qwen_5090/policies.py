"""Phase 11C quality only. Apply each fixed policy throughout the full prefix."""
import csv
from time import perf_counter
from unittest.mock import patch

import numpy as np

POLICIES = ("top64", "top128", "t0.925")
N = 256


def examples(cache):
    if __package__:
        from . import inputs
    else:
        import inputs

    texts = inputs.pq.read_table(cache / "news.parquet", columns=["article"])["article"]
    tok = inputs.AutoTokenizer.from_pretrained(cache / "model", local_files_only=True)
    with (inputs.ROOT / "Phase11C/results/anchors.csv").open(newline="") as f:
        anchors = list(csv.DictReader(f))
    if len(anchors) != 64 or len({r["article_sha256"] for r in anchors}) != 64:
        raise ValueError("Expected 64 distinct Phase 11C articles")
    rows, excluded = [], []
    for anchor in anchors:
        doc, cut = int(anchor["doc"]), int(anchor["char"])
        prefix, target = inputs.encode_target(tok, texts, doc, anchor["article_sha256"], cut)
        if len(prefix) < N:
            excluded.append(dict(doc=doc, char=cut, position=len(prefix)))
        else:
            rows.append((doc, prefix[-N:], target))
    print(f"Phase 11C: {len(rows)} targets, excluded short prefixes {excluded}", flush=True)
    return rows, excluded


def summarize(rows):
    """Phase11C/analyze.py uses identical resample indices for every metric."""
    n = len(rows)
    idx = np.random.default_rng(20261223).integers(n, size=(10000, n))
    result = dict(model=rows[0]["model"], policy=rows[0]["policy"], n=n)
    for field in ("nll", "delta", "tv", "agree"):
        values = np.array([r[field] for r in rows], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite {field}")
        result[field] = values.mean()
        result[field + "_lo"], result[field + "_hi"] = np.quantile(
            values[idx].mean(axis=1), [.025, .975])
    result["passes_means"] = result["delta"] <= .10 and result["tv"] <= .05
    result["passes_marginal_limits"] = result["delta_hi"] <= .10 and result["tv_hi"] <= .05
    return result


class Policy:
    """Change attention after Q/K normalization and RoPE, before mixing values."""
    def __init__(self, name):
        self.multiplier = .925 if name == "t0.925" else 1.
        self.k = int(name[3:]) if name.startswith("top") else None
        self.layers = 0

    def __call__(self, module, query, key, value, attention_mask, scaling, dropout=0., **kw):
        from transformers.models.qwen3.modeling_qwen3 import repeat_kv

        if (module.training or dropout or module.layer_idx != self.layers
                or query.size(-2) != N or key.size(-2) != N or attention_mask is None
                or kw.get("sliding_window") is not None):
            raise RuntimeError("Expected full causal Qwen3 attention without caching")
        self.layers += 1
        key = repeat_kv(key, module.num_key_value_groups)
        value = repeat_kv(value, module.num_key_value_groups)
        z = (query @ key.transpose(-1, -2)) * scaling
        z = z * self.multiplier + attention_mask[..., :N]
        if self.k:
            # Apply the mask first so early positions see only their causal prefix.
            top, indices = z.topk(self.k, dim=-1)
            p = z.new_zeros(z.shape).scatter_(-1, indices, top.softmax(-1))
        else:
            p = z.softmax(-1)
        return (p @ value).transpose(1, 2).contiguous(), p


def run(model, cache, results):
    """Run after inputs.prepare has verified the corpus and tokenizer files."""
    import torch
    from transformers.models.qwen3 import modeling_qwen3 as qwen

    start = perf_counter()
    rows, excluded = examples(cache)
    records = []
    with torch.inference_mode():
        for i in range(0, len(rows), 4):
            docs, prefixes, targets = zip(*rows[i:i+4])
            ids = torch.tensor(prefixes, device=model.device)
            y = torch.tensor(targets, device=model.device)
            idx = torch.arange(len(docs), device=model.device)

            def forward():
                logits = model(ids, use_cache=False, logits_to_keep=1).logits[:, -1]
                return logits.double().log_softmax(-1)

            def predict(name):
                hook = Policy(name)
                with patch.object(qwen, "eager_attention_forward", hook):
                    out = forward()
                if hook.layers != model.config.num_hidden_layers:
                    raise RuntimeError("Qwen did not call the eager hook in every layer")
                return out

            ref = forward()
            if i == 0:
                error = (predict("t1.0") - ref).abs().max().item()
                if not error < 5e-4:
                    raise ValueError(f"Phase 11C native replay failed: {error}")
            for name in POLICIES:
                alt = predict(name)
                nll = -alt[idx, y]
                delta = ref[idx, y] + nll
                tv = .5 * (ref.exp() - alt.exp()).abs().sum(-1)
                agree = (ref.argmax(-1) == alt.argmax(-1)).long()
                metrics = torch.stack((nll, delta, tv, agree), dim=1).tolist()
                for doc, (a, b, c, d) in zip(docs, metrics):
                    records.append(dict(model="qwen3_4b", doc=doc, policy=name,
                                        nll=a, delta=b, tv=c, agree=int(d)))
    summary = [summarize([r for r in records if r["policy"] == name]) for name in POLICIES]
    for filename, data in (("policies.csv", records), ("policies_summary.csv", summary)):
        with (results / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    return dict(targets=len(rows), tokens=N, exclusions=excluded,
                max_abs_logprob_error=error, seconds=perf_counter() - start)
