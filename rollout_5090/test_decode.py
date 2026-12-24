"""CPU-only checks including a complete random decoder with packed paths."""
from contextlib import nullcontext
import importlib.util
from unittest import TestCase, mock

import numpy as np
import torch

from .cache import KINDS, Layer
from .decode import FullLookup, backend, compare, rollout


class Caches(TestCase):
    def test_dense_gqa(self):
        # Independent FP64 implementation over entire visible prefixes.
        b, n, steps, h, g, d = 3, 23, 21, 6, 2, 8
        rng = torch.Generator().manual_seed(2398)
        prefix = [torch.randn(b, heads, n, d, generator=rng) for heads in (h, g, g)]
        new = [torch.randn(2*b, heads, steps, d, generator=rng) for heads in (h, g, g)]
        for window in (None, 7):
            q, k, v = (x[:, :, -(window or n):] for x in prefix)
            prior = [x.square().sum(-1, keepdim=True) for x in (q, k)]
            if window is None:
                prior = [x.sum(2, True) for x in prior]
            for kind in KINDS:
                state = k, v
                if kind != "exact":
                    linear = kind == "linear"
                    state = (window or n, v.sum(2, True),
                             k.sum(2, True) if linear else None,
                             k.transpose(-1, -2) @ v if linear else None)
                    if window:
                        state = state, k if linear else None, v
                layer = Layer(kind, (prior, state), n, window, steps)
                # The two paths begin with the same prefill and diverge completely.
                for t in range(steps):
                    actual = layer.step(*(x[:, :, t:t+1] for x in new),
                                        torch.tensor([t]), torch.tensor([n+t+1.]),
                                        torch.arange(steps) > t,
                                        torch.tensor([t % window]) if window else None)
                    length = window or n+t+1
                    qa, ka, va = (torch.cat((a, tail[:, :, :t+1]), 2)[:, :, -length:].double()
                                  for a, tail in zip((torch.cat((p, p)) for p in prefix), new))
                    ka, va = (x.repeat_interleave(h//g, 1) for x in (ka, va))
                    z = qa[:, :, -1:] @ ka.transpose(-1, -2)
                    z /= (qa.norm(dim=(2, 3), keepdim=True) * ka.norm(dim=(2, 3), keepdim=True))
                    w = {"exact": z.exp(), "linear": 1+z, "mean": torch.ones_like(z)}[kind]
                    expected = (w / w.sum(-1, True)) @ va
                    torch.testing.assert_close(actual, expected.float(), rtol=1e-5, atol=1e-6)

    def test_maximal_coupling(self):
        probabilities = torch.tensor([[.1, .2, .7], [.4, .2, .4], [.05, .05, .9]],
                                     dtype=torch.double)
        lp = probabilities.log()[:, None, None].expand(3, 2, 3, 3)
        u = torch.tensor([.02, .15, .65], dtype=torch.double)
        tokens, stats = compare(lp, u)
        self.assertTrue((tokens[:, 1] == torch.arange(3)).all())
        tv, kl, log_accept = stats[:, :, 1:4].unbind(-1)
        p, q = probabilities[0], probabilities[1:]
        torch.testing.assert_close(tv[:, 0], (p-q).abs().sum(-1)*.5)
        torch.testing.assert_close(kl[:, 0], (p * (p/q).log()).sum(-1))
        torch.testing.assert_close(log_accept.exp() @ p, 1-tv[:, 0])
        self.assertTrue((log_accept <= 0).all())
        torch.testing.assert_close(stats[:, :, 5], (q/p).log())

    def test_lookup(self):
        # Promote before multiplying, including rows absent from any prompt.
        x = torch.randn(100, 32).bfloat16()
        scale = torch.tensor(5.5)
        table = FullLookup(x, scale)
        ids = torch.tensor([[0, 2], [99, 63]])
        torch.testing.assert_close(table(ids), x.float()[ids]*scale, rtol=0., atol=0.)

    @torch.inference_mode()
    def test_transformer(self):
        # Use each study's pinned Transformers install for its own test.
        torch.manual_seed(311)
        is_gemma = importlib.util.find_spec("transformers.models.gemma4") is not None
        api, hf = backend("gemma" if is_gemma else "qwen")
        common = dict(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                      max_position_embeddings=256, pad_token_id=0)
        if is_gemma:
            config = hf.Gemma4TextConfig(
                **common, vocab_size_per_layer_input=97, hidden_size_per_layer_input=8,
                global_head_dim=16, num_kv_shared_layers=2, sliding_window=8,
                layer_types=["sliding_attention", "full_attention"]*2,
                final_logit_softcapping=.5)
            ctor = hf.Gemma4ForCausalLM
            context = nullcontext()
        else:
            config = hf.Qwen3Config(**common)
            ctor = hf.Qwen3ForCausalLM
            # Only the production prefill forces CUDA efficient SDPA.
            context = mock.patch("qwen_5090.scale.attention.sdpa_kernel",
                                 return_value=nullcontext())
        config._attn_implementation = "eager"
        model = ctor(config).eval()
        prompts = torch.randint(1, config.vocab_size, (3, 25))
        u = torch.rand(21, 3, dtype=torch.double)
        with context:
            stats, distinct, timing, checks = rollout(model, api, hf, prompts, u, 32,
                                                      microbatch=2, graph=False, verify=True)
        self.assertEqual(stats.shape, (21, 2, 3, 6))
        self.assertTrue(np.isfinite(stats).all())
        self.assertTrue((distinct > 0).all() and (distinct <= 21).all())
        self.assertEqual(timing["timed_steps"], 18)
        self.assertEqual(len(checks), 12)
        self.assertLess(max(row["max_tv"] for row in checks), 1e-5)
