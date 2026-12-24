"""GPU integration test with random parameters. Never writes study results."""
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import torch
from transformers import Gemma4TextConfig, Gemma4ForCausalLM

from model import Attention, native_parity, forward
import attention
from qwen_5090.scale.capture import capture
from qwen_5090.scale.benchmark import timed, tv, KINDS, STEPS
from report import summarize, plot
from study import validate, pilot


@torch.inference_mode()
def smoke(folder):
    torch.manual_seed(1234)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Exercise actual dispatch, as CUDA support for wide FP32 heads can
    # differ between PyTorch builds even when the selector accepts a shape.
    for width in (256, 512):
        q, k, v = (torch.randn(1, 8, 1024, width, device="cuda") for _ in range(3))
        q.mul_(width**-.5)
        with patch.object(attention, "_tiled_softmax", wraps=attention._tiled_softmax) as fallback:
            out = attention._sdpa(q, k, v, causal=True)
        result = "tiled fallback" if fallback.called else "efficient SDPA"
        print("FP32 head width", width, result, flush=True)
        torch.testing.assert_close(out, attention._tiled_softmax(q, k, v, causal=True),
                                   rtol=1e-4, atol=1e-5)
        del q, k, v, out, fallback
    # E4B local/global head dimensions and GQA. Each KV source also serves
    # one later layer of the same type, to exercise shared prefill and decode.
    config = Gemma4TextConfig(
        vocab_size=257, hidden_size=256, intermediate_size=512, num_hidden_layers=4,
        vocab_size_per_layer_input=257, hidden_size_per_layer_input=256,
        num_attention_heads=8, num_key_value_heads=2, head_dim=256, global_head_dim=512,
        num_kv_shared_layers=2, sliding_window=512, max_position_embeddings=32768,
        layer_types=["sliding_attention", "full_attention"]*2, final_logit_softcapping=30.)
    config._attn_implementation = "eager"
    model = Gemma4ForCausalLM(config).eval().cuda()
    ids = torch.randint(4,257,(2,16385),device="cuda")
    def docs(n):
        return ids[:, -n-1:].cpu().numpy()
    print("Random-weight reference", validate(model, docs))
    pilot(model, docs, {256: 2, 2048: 2})
    for n in (256, 2048, 16384):
        x = ids[:1, -n-1:-1]
        if n <= 2048:
            print("Random-weight parity", native_parity(model, x), flush=True)
        capture(model, folder, folder, n, ids.cpu().numpy(), np.array(["A","B"]), Attention, forward)
        for kind in KINDS:
            ref = forward(model, x, Attention("norm",kind), count=STEPS+1)[0]
            rec, lp = timed(model, x, kind, Attention, forward)
            gap = tv(ref,lp).max().item()
            if not gap < .001:
                raise ValueError(f"Cache mismatch {n} {kind} {gap}")
            print(n, kind, "max TV", gap, "cache MiB", rec["cache_mib"], flush=True)
    records, diagnostics = summarize(folder)
    plot(folder, records, diagnostics)
    print("Random-weight GPU check passed. No scientific results saved.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        smoke(Path(folder))
