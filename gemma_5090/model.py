"""Verified Gemma 4 text-only FP32 runner and stock Hugging Face parity checks."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
import numpy as np
from safetensors import safe_open
from accelerate import init_empty_weights
from transformers import Gemma4Config, Gemma4ForCausalLM

if __package__:
    from .attention import Attention
    from .inputs import CACHE, REVISION, ROOT, get_books, verify_model
else:
    from attention import Attention
    from inputs import CACHE, REVISION, ROOT, get_books, verify_model


def _load_text(path, config, device, ids):
    """Map the official text tensors to HF, retaining every needed lookup row."""
    config._attn_implementation = "eager"
    with init_empty_weights(include_buffers=False):
        model = Gemma4ForCausalLM(config)
    if not config.tie_word_embeddings:
        raise ValueError("Expected tied input/output projections")
    state = model.state_dict()
    lookup = "model.embed_tokens_per_layer.weight"
    prefix = "model.language_model."
    unused = {f"model.layers.{i}.self_attn.{part}.weight"
              for i, layer in enumerate(model.model.layers) if layer.self_attn.is_kv_shared_layer
              for part in ("k_proj", "v_proj", "k_norm", "v_norm")}
    found = {}
    with safe_open(str(path/"model.safetensors"), framework="pt", device="cpu") as f:
        for key in f.keys():
            if not key.startswith(prefix):
                continue
            dest = "model."+key[len(prefix):]
            if dest in unused:
                # The shared layers consume earlier K,V instead of these tensors.
                continue
            if dest not in state or dest in found:
                raise ValueError(f"Unexpected text weight {key}")
            x = f.get_tensor(key)
            if x.shape != state[dest].shape:
                raise ValueError(f"Shape mismatch for {key}")
            if dest == lookup:
                # No arithmetic on weights here. Preserve each required BF16 row
                # exactly, then promote to FP32 like all other parameters.
                ids = torch.as_tensor(ids, dtype=torch.long, device="cpu").unique()
                if not len(ids) or ids[0] < 0 or ids[-1] >= x.size(0):
                    raise ValueError("Invalid per-layer embedding lookup")
                compact = x.index_select(0,ids)
                index = torch.full((x.size(0),),-1,dtype=torch.long)
                index[ids] = torch.arange(len(ids))
                table = model.model.embed_tokens_per_layer
                table.num_embeddings = len(ids)
                table.weight = torch.nn.Parameter(torch.empty(compact.shape,device="meta"))
                table.register_buffer("lookup_row",index.to(device),persistent=False)
                # An unexpected ID maps to -1, rejected by nn.Embedding.
                table.register_forward_pre_hook(lambda m, args: (m.lookup_row[args[0]],))
                x = compact
            found[dest] = x.to(device=device,dtype=torch.float32)
    found["lm_head.weight"] = found["model.embed_tokens.weight"]
    model.load_state_dict(found, strict=True, assign=True)
    model.to(device=device)
    model.tie_weights()
    if model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr():
        raise RuntimeError("Expected a tied output embedding")
    if not all(p.device==torch.device(device) and p.dtype==torch.float32 for p in model.parameters()):
        raise RuntimeError("Expected FP32 on the requested device")
    if model.config._attn_implementation != "eager":
        raise RuntimeError("Attention hooks require eager attention")
    return model.eval()


def load(cache=CACHE, model_dir=None):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(20261227)
    start = perf_counter()
    path = Path(model_dir) if model_dir is not None else Path(cache) / "gemma4"
    verify_model(path)
    print(f"Verified {REVISION} in {perf_counter()-start:.2f}s", flush=True)
    config = Gemma4Config.from_pretrained(path, local_files_only=True).text_config
    with np.load(cache/"gemma_books.npz", allow_pickle=False) as f:
        ids = np.unique(np.concatenate((f["validation"], f["test"])))
    model = _load_text(path, config, "cuda:0", ids[ids>=0])
    print(torch.cuda.get_device_name(), "ready", round(perf_counter()-start, 2), flush=True)
    return model


@torch.inference_mode()
def forward(model, ids, hook, offset=0, count=16):
    """Evaluate the last count predictions. The attention hook owns any cache."""
    pos = torch.arange(offset, offset+ids.size(1), device=ids.device)[None]
    start = hook.calls
    with hook:
        h = model.model(ids, position_ids=pos, use_cache=False,
                        attention_mask={"full_attention": None, "sliding_attention": None}).last_hidden_state
    if hook.calls - start != model.config.num_hidden_layers:
        raise RuntimeError("Attention intervention missing")
    logits = model.lm_head(h[:, -count:])
    cap = model.config.final_logit_softcapping
    if cap is not None:
        logits = torch.tanh(logits/cap)*cap
    return logits.double().log_softmax(-1), h


@torch.inference_mode()
def native_parity(model, ids):
    """Compare 16 predictions to stock eager Gemma and one cached continuation."""
    n = ids.size(1)
    if n < 16:
        raise ValueError("Need at least 16 prediction positions")
    stock = model(ids, use_cache=False, output_hidden_states=True, logits_to_keep=16)
    ref = stock.logits.double().log_softmax(-1)
    hidden = stock.hidden_states[-1]
    del stock
    checks = dict(n=n)
    for cached in (False, True):
        hook = Attention("native", cache=cached)
        if cached:
            forward(model, ids[:, :-1], hook, count=1)
            lp, h = forward(model, ids[:, -1:], hook, offset=n-1, count=1)
        else:
            lp, h = forward(model, ids, hook)
        key = "cache_" if cached else ""
        ref_lp, ref_h = ref[:, -lp.size(1):], hidden[:, -h.size(1):]
        checks[key+"max_abs_hidden"] = (h-ref_h).abs().max().item()
        checks[key+"max_abs_logp"] = (lp-ref_lp).abs().max().item()
        checks[key+"max_tv"] = .5*(lp.exp()-ref_lp.exp()).abs().sum(-1).max().item()
    # Same TV tolerance as the Qwen scale study, over every scored position.
    if not (checks["max_tv"] <= .001 and checks["cache_max_tv"] <= .001):
        raise RuntimeError(f"Stock Gemma 4 parity check failed: {checks}")
    return checks


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--model", type=Path)
    args = p.parse_args()
    model = load(args.cache, args.model)
    for n in (256, 2048):
        val, keys = get_books(args.cache, "validation", n)
        ids = torch.as_tensor(val[:1, :-1], device="cuda", dtype=torch.long)
        print(json.dumps(dict(book_id=str(keys[0]), **native_parity(model, ids))), flush=True)
