"""Small CPU tests for cached Qwen3 sampling. No model download required."""
import unittest
from types import SimpleNamespace

import numpy as np

try:
    import torch
    import transformers
except ImportError:
    torch = None

if torch is not None:
    if __package__:
        from . import decode
    else:
        import decode


@unittest.skipIf(torch is None, "requires PyTorch and Transformers")
class DecodeTests(unittest.TestCase):
    def test_grouped_draws(self):
        # Identical logits for two query heads sharing a KV head. Identity
        # values make the returned vector equal to the empirical frequencies.
        module = SimpleNamespace(training=False, layer_idx=0, num_key_value_groups=2)
        seed = [20261226, 3, 256, 0, 435, 0]
        hook = decode.Intervention(4, True, 435, seed)
        q = torch.zeros(1, 2, 1, 4)
        kv = torch.eye(4).view(1, 1, 4, 4)
        out, freq = hook(module, q, kv, kv, None, .5)
        ref = np.random.default_rng(seed).multinomial(435, np.full((1, 2, 1, 4), .25))
        np.testing.assert_array_equal(freq.numpy(), ref.astype(np.float32) / 435)
        self.assertFalse(torch.equal(freq[0, 0], freq[0, 1]))
        torch.testing.assert_close(out, freq.transpose(1, 2))

    def test_centering_and_box(self):
        g = torch.Generator().manual_seed(71)
        q = torch.randn(1, 2, 8, generator=g, dtype=torch.float64)
        k = torch.randn(1, 2, 256, 8, generator=g)
        z = (q.unsqueeze(-2) * k.double()).sum(-1)
        p = z.softmax(-1).float()
        rows = decode.diagnostics(q, k, p, False)
        bounds = decode.diagnostics(q, k, p, True)
        torch.testing.assert_close(bounds[..., 2], z.log_softmax(-1).amax(-1))
        torch.testing.assert_close(bounds[..., 0], rows[..., 5] - np.log(256))
        self.assertTrue((bounds[..., :-1] >= bounds[..., 1:]).all())
        self.assertLess(rows[..., 6].max().item(), 1e-6)

    def test_cached_replay(self):
        cfg = transformers.Qwen3Config(num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, hidden_size=64, head_dim=16, intermediate_size=128,
            vocab_size=64, attn_implementation="eager")
        torch.manual_seed(123)
        model = transformers.Qwen3ForCausalLM(cfg).eval()
        tokens = torch.randint(64, (2, 257))
        args = (model, tokens[:, :-1], tokens[:, -1], 0, True, True)
        quality, bounds, err, gap = decode.decode_batch(*args)
        self.assertEqual(quality.shape, (2, 3, 3))
        self.assertEqual(bounds.shape, (2, 2, 4, 3))
        self.assertEqual(err, 0.)
        self.assertLess(gap, 1e-5)
        np.testing.assert_array_equal(quality, decode.decode_batch(*args)[0])
        self.assertIs(decode.qwen.eager_attention_forward, decode.NATIVE)


if __name__ == "__main__":
    unittest.main()
