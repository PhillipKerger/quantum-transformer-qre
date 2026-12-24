"""CPU reference tests for all five attention laws, including scale derivatives."""
import unittest
from unittest.mock import patch

import torch

if __package__:
    from . import synthetic
    from .decoder import Block, Decoder, EVALUATE, attend, scales
    from .reference import dense
else:
    import synthetic
    from decoder import Block, Decoder, EVALUATE, attend, scales
    from reference import dense


def projections(x, w, heads):
    b, t, d = x.shape
    packed = (x @ w.T).view(b, t, 3, heads, d // heads)
    return packed.permute(2, 0, 3, 1, 4).unbind(0)


def reference(x, w, heads, mode):
    """Recompute every prefix independently, using explicit FP64 weights."""
    x, w = x.double(), w.double()
    outputs = []
    for wh in zip(*(m.chunk(heads) for m in w.chunk(3)), strict=True):
        q, k, v = [x @ m.T for m in wh]
        alpha_w2 = torch.stack([m.square().sum() for m in wh]).max()
        rows = []
        for t in range(1, x.size(1)+1):
            z = q[:, t-1:t] @ k[:, :t].transpose(-2, -1)
            if mode == "standard":
                z = z / q.size(-1)**.5
            elif mode == "mean":
                z = torch.zeros_like(z)
            elif mode == "projected":
                z = z / (q[:, :t].norm(dim=(1, 2), keepdim=True)
                         * k[:, :t].norm(dim=(1, 2), keepdim=True))
            else:
                z = z / (x[:, :t].square().sum((1, 2), keepdim=True) * alpha_w2)
            if mode == "taylor":
                p = (1+z) / (1+z).sum(-1, keepdim=True)
            else:
                p = z.softmax(-1)
            rows.append(p @ v[:, :t])
        outputs.append(torch.cat(rows, dim=1))
    return torch.stack(outputs, dim=1).float()


class DecoderTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(128)
        self.x = torch.randn(2, 7, 6, generator=rng, requires_grad=True)
        # Choose a different largest projection for each head, including V.
        w = torch.randn(3, 3, 2, 6, generator=rng)
        w = w / w.norm(dim=(-2, -1), keepdim=True)
        self.norms = torch.tensor([1.6, 1.2, .9])
        w *= (.6 + torch.diag(self.norms-.6))[:, :, None, None]
        self.w = w.view(18, 6).requires_grad_()
        self.count = torch.arange(1, 8, dtype=torch.float32)[:, None]
        self.probe = torch.randn(2, 3, 7, 2, generator=rng)

    @torch.no_grad()
    def test_dense_decoder(self):
        ids, _ = synthetic.batch("recall", 3, 64, torch.Generator().manual_seed(1), "cpu")
        with torch.random.fork_rng(devices=[]), patch.dict("sys.modules", {"synthetic": synthetic}):
            torch.random.default_generator.manual_seed(2)
            for task in ("paired", "recall"):
                model = Decoder(task)
                original = {key: value.clone() for key, value in model.state_dict().items()}
                for mode in EVALUATE:
                    with self.subTest(task=task, mode=mode):
                        expected = dense(model, ids, mode)
                        self.assertEqual(expected.dtype, torch.float64)
                        torch.testing.assert_close(model(ids, mode).double(), expected,
                                                   atol=2e-6, rtol=1e-5)
                torch.testing.assert_close(model.state_dict(), original, atol=0, rtol=0)
                self.assertTrue(model.training)

    def test_attention_and_derivatives(self):
        # Comparing derivatives of a nonconstant linear functional detects
        # detached denominators even when all forward outputs agree.
        for mode in EVALUATE:
            with self.subTest(mode=mode):
                x, w = self.x, self.w
                actual = attend(mode, x, w, *projections(x, w, 3), self.count)
                expected = reference(x, w, 3, mode)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                grads = torch.autograd.grad(actual, (x, w), self.probe)
                target = torch.autograd.grad(expected, (x, w), self.probe)
                torch.testing.assert_close(grads, target, rtol=2e-5, atol=2e-6)

    def test_scale_and_contraction(self):
        q, k, _ = projections(self.x, self.w, 3)
        for mode in ("guo", "taylor", "projected"):
            with self.subTest(mode=mode):
                s = scales(mode, self.x, self.w, q, k)
                z = ((q @ k.transpose(-2, -1)) * s).tril()
                self.assertLessEqual(z.norm(dim=-1).max().item(), 1.000001)
                if mode != "projected":
                    a = self.x.square().sum(-1).cumsum(-1)
                    expected = 1 / (a[:, None] * self.norms.square()[None, :, None])
                    torch.testing.assert_close(s[..., 0], expected)

    def test_block_causality(self):
        block = Block(6, 3)
        alt = self.x.detach().clone()
        alt[:, 4:] = -30 * alt[:, 4:]
        for mode in EVALUATE:
            with self.subTest(mode=mode):
                out = block(self.x, mode, self.count)[:, :4]
                changed = block(alt, mode, self.count)[:, :4]
                torch.testing.assert_close(out, changed, rtol=0, atol=0)
                grad, = torch.autograd.grad(out.square().sum(), self.x)
                self.assertEqual(torch.count_nonzero(grad[:, 4:]).item(), 0)

    def test_singleton_and_zero_scale(self):
        # At the first position the unnormalized Taylor mass can be zero.
        for scale in (0., 1.):
            x = torch.tensor([[[1.], [2.]]], requires_grad=True)
            w = torch.tensor([[scale], [-scale], [.5*scale]], requires_grad=True)
            for mode in ("taylor", "guo", "projected"):
                with self.subTest(scale=scale, mode=mode):
                    q, k, v = projections(x, w, 1)
                    out = attend(mode, x, w, q, k, v, self.count[:2])
                    torch.testing.assert_close(out[:, :, 0], v[:, :, 0])
                    self.assertTrue(torch.isfinite(out).all())
                    grads = torch.autograd.grad(out.sum(), (x, w))
                    self.assertTrue(all(torch.isfinite(g).all() for g in grads))


if __name__ == "__main__":
    unittest.main()
