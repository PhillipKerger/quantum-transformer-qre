"""CPU tests for Gemma window semantics, rolling statistics and true cached decoding."""
import math
from types import SimpleNamespace
import unittest

import torch

if __package__:
    from .attention import Attention, _tiled_softmax, gemma
    from .reference import Dense, dense
else:
    from attention import Attention, _tiled_softmax, gemma
    from reference import Dense, dense


class GemmaChecks(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(6643)
        self.qkv = [torch.randn(2, 211, h, 8, generator=rng).transpose(1, 2) for h in (4, 2, 2)]
        self.native = .2  # Deliberately different from 1/sqrt(d_head).

    def call(self, hook, window, a, b):
        layer = SimpleNamespace(training=False, scaling=self.native, sliding_window=window,
                                num_key_value_groups=2, layer_idx=0)
        return hook(layer, *(x[:, :, a:b] for x in self.qkv), None,
                    scaling=self.native, sliding_window=window)[0]

    @torch.inference_mode()
    def test_dense_and_cached(self):
        for window in (None, 16, 64):
            for mode in ("norm", "native", "geo50", "t925"):
                for kind in ("exact", "mean", "linear"):
                    with self.subTest(window=window, mode=mode, kind=kind):
                        expected = dense(*self.qkv, mode, kind, self.native, window)[0]
                        hook = Attention(mode, kind, cache=True)
                        pre = self.call(hook, window, 0, 208)
                        tail = [self.call(hook, window, j, j+1) for j in range(208, 211)]
                        actual = torch.cat([pre]+tail, dim=1)
                        torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-6)
                        if window:
                            prior, state = hook.past[0]
                            if kind != "mean":
                                self.assertEqual(prior[0].size(-2), window)
                            history = state if kind == "exact" else state[1:]
                            for x in history:
                                if x is not None:
                                    self.assertEqual(x.size(-2), window)
                                    self.assertEqual(x.untyped_storage().nbytes(), x.numel()*4)

    @torch.inference_mode()
    def test_short_and_boundary(self):
        for kind in ("exact", "linear", "mean"):
            hook = Attention("norm", kind, cache=True)
            out = [self.call(hook, 16, 0, 14)]
            for j in range(14, 20):
                out.append(self.call(hook, 16, j, j+1))
            expected = dense(*(x[:, :, :20] for x in self.qkv), "norm", kind, self.native, 16)[0]
            torch.testing.assert_close(torch.cat(out, dim=1), expected, rtol=2e-5, atol=3e-6)
            direct = self.call(Attention("norm", kind), 16, 0, 17)
            torch.testing.assert_close(direct, expected[:, :17], rtol=2e-5, atol=3e-6)

    @torch.inference_mode()
    def test_diagnostic_support(self):
        for window in (None, 16):
            n = window or 192
            hook = Attention("norm", capture=True)
            self.call(hook, window, 0, 192)
            stats, diag = hook.stats[0], hook.diag[0]
            _, w, z = dense(*(x[:, :, :192] for x in self.qkv), "norm", "exact", self.native, window)
            p, raw = w[:, :, -1, -n:], z[:, :, -1, -n:]
            torch.testing.assert_close(stats[..., 5], p.amax(-1).float())
            torch.testing.assert_close(stats[..., 8], raw.logsumexp(-1).float())
            torch.testing.assert_close(diag[..., 0], ((p-1/n).abs().sum(-1)*.5).float())
            torch.testing.assert_close(diag[..., 4], raw.norm(dim=-1).float())
            self.assertAlmostEqual(float(diag[0,0,8]), (math.e-2)*math.exp(1/math.sqrt(n))/n)
            self.assertEqual(hook.windows, [window])

    @torch.inference_mode()
    def test_wide_head_fallback(self):
        rng = torch.Generator().manual_seed(79)
        q, k, v = (torch.randn(1, 2, 563, 512, generator=rng) for _ in range(3))
        q.mul_(.05)
        mask = torch.full((563, 563), -torch.inf).triu_(1)
        expected = ((q @ k.transpose(-2, -1)) + mask).softmax(-1) @ v
        for opts in (dict(causal=True), dict(mask=mask)):
            torch.testing.assert_close(_tiled_softmax(q, k, v, **opts), expected)
        torch.testing.assert_close(_tiled_softmax(q[:, :, -1:], k, v), expected[:, :, -1:])

    @torch.inference_mode()
    def test_shared_gemma(self):
        # Tiny random model, with E4B's real 512-token local window, mixed
        # head widths, per-layer input embeddings and both KV sharing types.
        config = gemma.Gemma4TextConfig(
            vocab_size=89, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
            vocab_size_per_layer_input=89, hidden_size_per_layer_input=8,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, global_head_dim=16,
            num_kv_shared_layers=2, sliding_window=512, max_position_embeddings=4096,
            layer_types=["sliding_attention", "full_attention"]*2, final_logit_softcapping=.5,
        )
        config._attn_implementation = "eager"
        torch.manual_seed(817)
        model = gemma.Gemma4ForCausalLM(config).eval()
        modules = [layer.self_attn for layer in model.model.layers]
        self.assertEqual([a.kv_shared_layer_index for a in modules], [None, None, 0, 1])
        self.assertEqual([a.scaling for a in modules], [1.]*4)
        unmasked = dict(full_attention=None, sliding_attention=None)

        def run(ids, hook, offset=0):
            pos = torch.arange(offset, offset+ids.size(1))[None]
            with hook:
                return model(ids, position_ids=pos, use_cache=False,
                             attention_mask=unmasked).logits

        for n in (256, 513, 1040):
            ids = torch.randint(4, 89, (1, n))
            expected = model(ids, use_cache=False).logits
            hook = Attention("native", capture=n%16 == 0)
            torch.testing.assert_close(run(ids, hook), expected, rtol=1e-4, atol=2e-5)
            self.assertEqual(hook.windows, [512, None]*2)
            if hook.capture:
                for diag in hook.diag:
                    torch.testing.assert_close(diag[..., 7], torch.ones(1, 4))
            native = Attention("native", cache=True)
            run(ids[:, :-1], native)
            step = run(ids[:, -1:], native, n-1)
            torch.testing.assert_close(step, expected[:, -1:], rtol=1e-4, atol=2e-5)
            for kind in ("exact", "linear", "mean"):
                full = run(ids, Attention("norm", kind))
                if n == 513:
                    ref = run(ids, Dense("norm", kind))
                    torch.testing.assert_close(full, ref, rtol=1e-4, atol=2e-5)
                cached = Attention("norm", kind, cache=True)
                pre = run(ids[:, :-1], cached)
                last = run(ids[:, -1:], cached, n-1)
                self.assertEqual(len(cached.past), 4)
                torch.testing.assert_close(torch.cat((pre, last), 1), full, rtol=1e-4, atol=2e-5)


if __name__ == "__main__":
    unittest.main()
