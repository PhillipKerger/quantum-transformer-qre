"""CPU checks for the causal scaling, diagnostics and book-level comparisons."""
import math
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    if __package__:
        from .attention import factors, rows
        from .design import GRID, FIELDS, METRICS
    else:
        from attention import factors, rows
        from design import GRID, FIELDS, METRICS


@unittest.skipIf(torch is None, "requires PyTorch")
class ScalingTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(41)
        self.q, self.k, self.v = [torch.randn(2, h, 32, 8, generator=rng)*2 for h in (4, 2, 2)]

    def test_envelope(self):
        q, k = self.q, self.k
        raw = q @ k.repeat_interleave(2, 1).transpose(-2, -1)
        for mode in GRID:
            alpha, s, c, _ = factors(q, k, mode)
            with self.subTest(mode=mode):
                for i in (0, 1, 12, 31):
                    expected = (q[:, :, :i+1].norm(dim=(2, 3))
                                * k[:, :, :i+1].norm(dim=(2, 3)).repeat_interleave(2, 1))
                    torch.testing.assert_close(alpha[..., i, 0], expected)
                self.assertGreater(float((1+(raw*s/c).tril()).min()), 0.)
                if mode == "norm":
                    self.assertEqual(float(c.max()), 1.)
                    self.assertLessEqual(float((raw*s).tril().norm(dim=-1).max()), 1.000001)
                if mode == "geo50":
                    torch.testing.assert_close(s.square()*alpha, torch.full_like(s, 8**-.5))
                if mode == "t925":
                    torch.testing.assert_close(s, torch.full_like(s, .925 / math.sqrt(8)))
                prior = factors(q[:, :, :-1], k[:, :, :-1], mode)[-1]
                saved = factors(q[:, :, -1:], k[:, :, -1:], mode, prior)
                for full, tail in zip((alpha, s, c), saved[:3], strict=True):
                    torch.testing.assert_close(full[:, :, -1:], tail)

    def test_final_query(self):
        q, k, v = self.q, self.k, self.v
        alpha, s, c, _ = factors(q, k, "norm")
        stats, diag = rows(q, k, v, alpha, s, c)
        z = (q[:, :, -1:] @ k.repeat_interleave(2, 1).transpose(-2, -1)).squeeze(2)
        z = z * s[:, :, -1]
        p = z.softmax(-1)
        lin = (1+z) / (1+z).sum(-1, keepdim=True)
        torch.testing.assert_close(stats[..., FIELDS.index("pmax")], p.amax(-1))
        torch.testing.assert_close(stats[..., FIELDS.index("raw_logZ")], z.logsumexp(-1))
        torch.testing.assert_close(diag[..., METRICS.index("linear_tv")], .5*(p-lin).abs().sum(-1))
        self.assertTrue((stats[..., FIELDS.index("logZ_lower")] <= stats[..., FIELDS.index("logZ")]).all())
        self.assertTrue((diag[..., METRICS.index("linear_tv")] <=
                         diag[..., METRICS.index("taylor_tv_bound")]).all())
