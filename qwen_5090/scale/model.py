"""FP32 runner and small validation-set time/memory pilot."""
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModelForCausalLM

if __package__:
    from .attention import Attention
    from ..inputs import ROOT, REVISION, WEIGHTS, FILES, verify
else:
    from attention import Attention
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from inputs import ROOT, REVISION, WEIGHTS, FILES, verify


def load(cache):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(20261227)
    start = perf_counter()
    for file, digest in FILES.items():
        verify(cache / "model" / file, digest)
    for i, digest in enumerate(WEIGHTS, 1):
        verify(cache / "model" / f"model-{i:05}-of-00003.safetensors", digest)
    print(f"Verified {REVISION} in {perf_counter()-start:.2f}s", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        cache / "model", torch_dtype=torch.float32, local_files_only=True,
        device_map={"": "cuda:0"}, attn_implementation="eager", use_safetensors=True,
    ).eval()
    if not all(p.is_cuda and p.dtype == torch.float32 for p in model.parameters()):
        raise RuntimeError("Expected full FP32 model on CUDA")
    print(torch.cuda.get_device_name(), "ready", round(perf_counter()-start, 2), flush=True)
    return model


def forward(model, ids, hook, offset=0, count=16):
    pos = torch.arange(offset, offset+ids.size(1), device=ids.device)[None]
    start = hook.calls
    with hook:
        h = model.model(ids, position_ids=pos, use_cache=False,
                        attention_mask={"full_attention": None}).last_hidden_state
    if hook.calls - start != model.config.num_hidden_layers:
        raise RuntimeError("Attention intervention missing")
    lp = model.lm_head(h[:, -count:]).double().log_softmax(-1)
    return lp, h


@torch.inference_mode()
def pilot():
    cache = ROOT / "tmp"
    a = np.load(cache / "scale_books.npz")["validation"]
    model = load(cache)
    for n in (256, 1024, 4096, 16384):
        ids = torch.as_tensor(a[:1, -n-1:-1], device="cuda", dtype=torch.long)
        for mode, kind in [("native","exact"), ("norm","exact"), ("norm","mean"),
                           ("norm","linear"), ("t750","linear")]:
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            lp, hidden = forward(model, ids, Attention(mode, kind, capture=True))
            assert torch.isfinite(lp).all()
            print(n, mode, kind, round(perf_counter()-start, 3),
                  round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
            del lp, hidden


if __name__ == "__main__":
    pilot()
