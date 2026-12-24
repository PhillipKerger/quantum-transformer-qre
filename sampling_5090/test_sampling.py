"""CPU tests. Add --checkpoints for cached corpus and real training artifacts."""
import sys
import unittest

import numpy as np
import torch

import kernels as K
from corpus import LENGTHS, corpus
from model import (DIM, HEADS, LAWS, SEEDS, WIDTH, Layer, checkpoint, input_scale,
                   positions, training_input_estimate, weight_scale)
from study import evaluate, seed_for
from tight_5090.norms import input2
from training_5090.decoder import attend, scales

CHECKPOINTS = "--checkpoints" in sys.argv
if CHECKPOINTS:
    sys.argv.remove("--checkpoints")


class Arithmetic(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(79)

    def test_softmax_law_and_stopping_counts(self):
        # Basis V means the sample itself reports the chosen index.
        z = torch.tensor([[.8, -.3, .13, 0], [-.6, .3, .3, .1]], dtype=torch.double)
        q = torch.ones(2, 1, dtype=z.dtype)
        v = torch.eye(4, dtype=z.dtype).expand(2, -1, -1)
        b = torch.tensor([1., .3], dtype=z.dtype)
        gen = torch.Generator().manual_seed(7743)
        y, stops, drawn = K.sample(q, z[:, :, None], v, q[:, 0], b,
                                   (1, 8), 24000, gen, first_chunk=4)
        self.assertGreater(drawn, 8)  # multiple extensions of the proposal stream
        self.assertLessEqual(int(stops.max()), drawn)
        self.assertTrue((stops[..., 1] - stops[..., 0] >= 7).all())
        p = z.softmax(-1)
        expected = b.exp() / z.exp().mean(-1)
        for j, m in enumerate([1, 8]):
            torch.testing.assert_close(y[:, :, j].mean(1), p, atol=.011, rtol=0)
            cost = stops[:, :, j].double().mean(-1) / m
            torch.testing.assert_close(cost, expected, atol=.04, rtol=0)
            mse = (y[:, :, j] - p[:, None]).square().sum(-1).mean(-1)
            torch.testing.assert_close(mse, (1 - p.square().sum(-1)) / m, atol=0, rtol=.03)

    def test_zero_bound_and_replay(self):
        k = torch.zeros(2, 7, 3, dtype=torch.double)
        q = k[:, 0]
        v = torch.randn_like(k)

        def generate():
            gen = torch.Generator().manual_seed(seed_for((12, "FF"), "unit", "accuracy"))
            return K.sample(q, k, v, torch.ones(2), torch.zeros(2), (3, 6), 5, gen)

        y, stops, _ = generate()
        torch.testing.assert_close(stops, torch.tensor([3, 6]).expand_as(stops))
        torch.testing.assert_close(y, generate()[0], rtol=0, atol=0)

    def test_cross_checks(self):
        k, v = torch.randn(2, 3, 16, 4, dtype=torch.double)
        q = torch.randn(3, 4, dtype=torch.double)
        scale = torch.full((3,), .05, dtype=q.dtype)
        z = (k * q[:, None]).sum(-1) * scale[:, None]
        b = K.cauchy(q, K.max_key_norm(k), scale)
        self.assertTrue((z.abs().amax(-1) <= b).all())
        stats = K.moments(k, v)
        y, audit = K.diagnostics(q, k, v, scale, b, stats)
        torch.testing.assert_close(y, torch.einsum("hn,hnd->hd", z.softmax(-1), v))
        weights = (1 + z) / (1 + z).sum(1, keepdim=True)
        torch.testing.assert_close(K.taylor(q, stats, scale, k.size(1)),
                                   torch.einsum("hn,hnd->hd", weights, v))
        torch.testing.assert_close(audit["unit_cost"], torch.exp(z - 1).mean(-1).reciprocal())
        with self.assertRaises(ValueError):
            K.diagnostics(q, k, v, scale, b * 0, stats)

    def test_final_spectral_solver(self):
        for n in (16, 48, 113):
            x = torch.randn(n, 32, dtype=torch.double)
            torch.testing.assert_close(training_input_estimate(x), input2(x[None], True)[0, -1])
            torch.testing.assert_close(input_scale(x, "SS"), torch.linalg.matrix_norm(x, 2)**2)


@unittest.skipUnless(CHECKPOINTS, "requires local trained checkpoints and PG-19 books")
class Trained(unittest.TestCase):
    @torch.inference_mode()
    def test_end_to_end(self):
        rows, windows = corpus()
        self.assertEqual([sum(r["tokens"] >= n for r in rows) for n in LENGTHS],
                         [32, 32, 32, 32, 30, 20, 10])
        self.assertEqual(len(windows), 10)
        ids = torch.as_tensor(next(iter(windows.values()))[-256:], dtype=torch.long)
        for law in LAWS:
            for seed in SEEDS:
                model, _ = checkpoint(law, seed)
                if seed != SEEDS[0]:
                    continue
                p = positions(1024)
                torch.testing.assert_close(p, model.pos, rtol=0, atol=0)
                layer = Layer(model, p)
                x = layer.hidden(ids)
                k, v = layer.kv(x)
                q = layer.query(x)
                w = layer.weight
                all_q, all_k, all_v = model.layers[0].qkv(x).view(
                    -1, 3, HEADS, DIM).permute(1, 2, 0, 3).unbind(0)
                for a, b in [(all_k, k), (all_v, v), (all_q[:, -1], q)]:
                    torch.testing.assert_close(a.double(), b, atol=1e-5, rtol=1e-5)
                sw = weight_scale(w, law)
                sx = input_scale(x, law)
                if law == "SS":
                    direct = torch.linalg.matrix_norm(w.double().view(3, HEADS, DIM, WIDTH), 2)
                    torch.testing.assert_close(sw, direct.square().amax(0))
                    torch.testing.assert_close(training_input_estimate(x),
                                               input2(x[None].double(), True)[0, -1])
                else:
                    full = (all_q[None], all_k[None], all_v[None])
                    s = scales("guo", x[None], w, *full[:2])[0, :, -1, 0]
                    torch.testing.assert_close(s.double(), 1 / (sx * sw), atol=0, rtol=1e-5)
                    y = attend("guo", x[None], w, *full, model.count[:256])[0, :, -1]
                    torch.testing.assert_close(y.double(), K.exact(q, k, v, 1 / (sx * sw)),
                                               atol=1e-5, rtol=1e-5)
                out = evaluate(layer, ids, law, (law, seed, "CPU"), (4, 64), 4, 2)
                self.assertEqual(out["proposals"].shape, (2, HEADS, 4, 2))
                self.assertTrue(np.all(out["proposals"][..., -1] >= 64))


if __name__ == "__main__":
    unittest.main(verbosity=2)
