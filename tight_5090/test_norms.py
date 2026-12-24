"""Independent CPU SVD checks for the tight scale solvers and causal attention."""
import unittest

import torch

if __package__:
    from .norms import Law, input2, scales, weight2
else:
    from norms import Law, input2, scales, weight2


def squared_schatten(s, p):
    # Scale out the largest singular value before taking high powers.
    top = s.amax(-1)
    unit = s / top.clamp_min(1e-30).unsqueeze(-1)
    return top.square() * unit.pow(p).sum(-1).pow(2 / p)


def projected(x, w, heads):
    b, t, d = x.shape
    return (x @ w.T).view(b, t, 3, heads, d//heads).permute(2, 0, 3, 1, 4).unbind(0)


class ScaleTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator(device="cpu").manual_seed(910)
        self.x = torch.randn(2, 13, 12, generator=self.rng)
        self.w = torch.randn(3, 3, 4, 12, generator=self.rng)
        # Force three different maximizing projections (Q, K and V).
        self.w[range(3), range(3)] *= 20
        self.w = self.w.reshape(36, 12)

    def test_weight_upper_bound(self):
        for w in (self.w, torch.eye(12).repeat(3, 1), self.w[:, :1].expand(-1, 12)):
            singular = torch.linalg.svdvals(w.double().reshape(3, 3, 4, 12))
            spectral = singular[..., 0].square().amax(0)
            frob = singular.square().sum(-1).amax(0)
            torch.testing.assert_close(weight2(w, 3, False).double(), frob, rtol=2e-6, atol=1e-7)
            for rounds in (0, 1, 4, 14):
                with self.subTest(rounds=rounds):
                    p = 2**(rounds+2)
                    estimate = weight2(w, 3, True, rounds=rounds).double()
                    expected = squared_schatten(singular, p).amax(0)
                    torch.testing.assert_close(estimate, expected, rtol=4e-6, atol=1e-7)
                    self.assertTrue((estimate >= spectral*(1-4e-6)).all())
                    self.assertTrue((estimate <= spectral*4**(2/p)*(1+4e-6)).all())

    def test_every_prefix_vs_svd(self):
        rows = torch.eye(12)
        # Includes a leading eigenvector orthogonal to the ones initializer
        # and an exactly zero iterate, where a Rayleigh lower bound fails.
        degenerate = torch.stack((rows[0]*4, -rows[0]*4, rows[1], rows[1], rows[2]))
        for x in (self.x, rows[None], degenerate[None], self.x[:, :1].expand(-1, 13, -1)):
            singular = [torch.linalg.svdvals(x[:, :i].double()) for i in range(1, x.size(1)+1)]
            spectral = torch.stack([s[:, 0].square() for s in singular], dim=1)
            s8 = torch.stack([squared_schatten(s, 8) for s in singular], dim=1)
            frob = torch.stack([s.square().sum(-1) for s in singular], dim=1)
            torch.testing.assert_close(input2(x, False).double(), frob, rtol=2e-6, atol=1e-7)
            for iterations in (1, 14):
                for dtype, tol in ((torch.float32, 4e-6), (torch.float64, 1e-12)):
                    with self.subTest(iterations=iterations, dtype=dtype):
                        estimate = input2(x.to(dtype), True, iterations=iterations).double()
                        self.assertTrue((estimate >= spectral*(1-tol)).all())
                        self.assertTrue((estimate <= s8*(1+tol)).all())

    def test_prefix_gradients(self):
        cut = 7
        for code in ("FF", "FS", "SF", "SS"):
            with self.subTest(code=code):
                x, w = self.x.clone().requires_grad_(), self.w.clone().requires_grad_()
                a, b = scales(x, w, 3, code)
                alt = x.detach().clone()
                alt[:, cut:] *= -31
                other, _ = scales(alt, w, 3, code)
                torch.testing.assert_close(a[:, :cut], other[:, :cut], rtol=0, atol=0)
                dx, dw = torch.autograd.grad((a[:, cut-1].log().sum()+b.log().sum()), (x, w))
                self.assertEqual(torch.count_nonzero(dx[:, cut:]).item(), 0)
                self.assertTrue(torch.isfinite(dx).all() and torch.isfinite(dw).all())
                # Euler's identity for squared scales also checks gradient flow.
                self.assertAlmostEqual(float((dx*x.detach()).sum()), 2*x.size(0), places=4)
                self.assertAlmostEqual(float((dw*w.detach()).sum()), 2*b.numel(), places=4)

    def test_attention_contraction_and_backward_causality(self):
        cut, heads = 7, 3
        count = torch.arange(1, self.x.size(1)+1)[:, None]
        for code in ("FF", "FS", "SF", "SS", "t925"):
            for kind in ("softmax", "taylor"):
                with self.subTest(code=code, kind=kind):
                    x, w = self.x.clone().requires_grad_(), self.w.clone().requires_grad_()
                    q, k, v = projected(x, w, heads)
                    obs = Law(code, kind)(x, w, q, k, v, count)
                    if code != "t925":
                        a, b = scales(x, w, heads, code)
                        z = (q @ k.transpose(-2, -1)) / (a[:, None, :, None]*b[None, :, None, None])
                        self.assertLessEqual(z.tril().norm(dim=-1).max().item(), 1+1e-5)
                        if kind == "taylor":
                            weights = (1 + z.double()).tril()
                            p = weights / weights.sum(-1, keepdim=True)
                        else:
                            mask = torch.ones_like(z, dtype=torch.bool).triu(1)
                            p = z.double().masked_fill(mask, -torch.inf).softmax(-1)
                        torch.testing.assert_close(obs.double(), p @ v.double(), rtol=2e-5, atol=2e-5)
                    dx, dw = torch.autograd.grad(obs[:, :, :cut].square().mean(), (x, w))
                    self.assertTrue(torch.isfinite(dx).all() and torch.isfinite(dw).all())
                    self.assertEqual(torch.count_nonzero(dx[:, cut:]).item(), 0)


if __name__ == "__main__":
    unittest.main()
