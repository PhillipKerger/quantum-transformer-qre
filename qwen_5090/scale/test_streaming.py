"""CPU checks against direct causal weights with no checkpoint download."""
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    if __package__:
        from .streaming import stream
    else:
        from streaming import stream


@unittest.skipIf(torch is None, "requires PyTorch")
class StreamingTests(unittest.TestCase):
    def check(self, mode, dtype, length, h, g):
        rng = torch.Generator().manual_seed(700)
        def make(heads):
            return torch.randn(2, length, heads, 8, generator=rng).transpose(1, 2).to(dtype)

        q, k, v = make(h), make(g), make(g)
        scale = torch.rand(2, h, length, 1, generator=rng) / 32
        kk, vv = (x.double().repeat_interleave(h//g, dim=1) for x in (k, v))
        score = (q.double() @ kk.transpose(-2, -1)) * scale
        w = (1 + score if mode == "taylor" else torch.ones_like(score)).tril()
        self.assertGreaterEqual(w.min().item(), 0)
        expected = (w @ vv / w.sum(-1, keepdim=True)).to(dtype)
        result, final = stream(q, k, v, scale, mode)
        opts = dict(rtol=1e-5, atol=2e-6) if dtype == torch.float32 else dict(rtol=.008, atol=.0001)
        torch.testing.assert_close(result, expected, **opts)
        pieces, state, start = [], None, 0
        for end in (2, length-2, length-1, length):
            seg = [x[..., start:end, :] for x in (q, k, v, scale)]
            out, state = stream(*seg, mode, state)
            start = end
            pieces.append(out)
        torch.testing.assert_close(torch.cat(pieces, dim=-2), expected, **opts)
        for cached in (state, final):
            self.assertEqual(cached[0], length)
            for tensor in cached[1:]:
                if tensor is not None:
                    self.assertEqual(tensor.dtype, torch.float32)
                    self.assertEqual(tensor.untyped_storage().nbytes(), tensor.numel() * 4)
            torch.testing.assert_close(cached[1], v.float().sum(-2, keepdim=True))
            if mode == "taylor":
                torch.testing.assert_close(cached[2], k.float().sum(-2, keepdim=True))
                torch.testing.assert_close(cached[3], k.float().transpose(-2, -1) @ v.float(),
                                           atol=3e-5, rtol=1e-5)
            else:
                self.assertEqual(cached[2:], (None, None))

    def test_causal_and_cached(self):
        for mode in ("mean", "taylor"):
            for dtype in (torch.float32, torch.bfloat16):
                for t, h, g in ((8, 2, 2), (128, 4, 1), (195, 8, 2)):
                    with self.subTest(mode=mode, dtype=dtype, length=t, heads=h):
                        self.check(mode, dtype, t, h, g)


if __name__ == "__main__":
    unittest.main()
