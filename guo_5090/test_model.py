"""CPU checks against the independent NumPy implementation in this repository."""
import unittest

import numpy as np
import torch

from classical_evaluation.src import evaluation as ref
from guo_5090.audit import audit, distances, predict, validate
from guo_5090.block import Block, LAWS, Network, ff_scale, unit
from guo_5090.plan import design
from training_5090.synthetic import VALUE, batch


def reference_layer(layer):
    q, k, v = (m.detach().numpy().T for m in layer.qkv.weight.chunk(3))
    return ref.Layer(q, k, v, layer.up.weight.detach().numpy().T, layer.down.weight.detach().numpy().T)


class GuoTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7789)
        self.rng = torch.Generator().manual_seed(5577)

    @torch.no_grad()
    def test_against_classical_evaluation(self):
        model = Network("count", 32, 3).double()
        x0 = unit(torch.randn(1, 17, 32, dtype=torch.double))
        for mode in LAWS:
            x = x0
            s = x0.numpy()[0]
            for layer in model.layers:
                w = reference_layer(layer)
                if mode == "taylor":
                    z = (s@w.wq) @ (s@w.wk).T / ref.guo_denominator(s, w)
                    weights = np.tril(1+z)
                    a = (weights / weights.sum(-1, keepdims=True)) @ (s@w.wv)
                else:
                    a, _ = ref.attention(s, w, {"standard":"A", "guo":"B", "mean":"C"}[mode])
                s, g1, g2 = ref.post_attention(s, a, w)
                prev = x
                x = layer(prev, mode)
                y, info = layer(prev, mode, audit=True)
                for got, want in [(info["attn"], a), (info["gamma1"], g1), (info["gamma2"], g2),
                                  (x, s), (y, s)]:
                    np.testing.assert_allclose(got.numpy()[0], want, atol=3e-14, rtol=3e-14)

    @torch.no_grad()
    def test_full_scale_includes_value_and_is_causal(self):
        layer = Block(32, 1).double()
        layer.qkv.weight[64:] *= 100
        x = unit(torch.randn(2, 16, 32, dtype=torch.double))
        w = reference_layer(layer)
        self.assertAlmostEqual(ff_scale(layer.qkv.weight, 16).item() /
                               ref.guo_denominator(x[0].numpy(), w), 1.)
        noise = unit(torch.randn_like(x[:, 8:]))
        changed = torch.cat((x[:, :8], noise), 1)
        for mode in LAWS:
            torch.testing.assert_close(layer(x, mode)[:, :8], layer(changed, mode)[:, :8])
        _, info = layer(x, "guo", audit=True)
        self.assertLessEqual(info["max_logit"].max(), 1/16)
        self.assertEqual(torch.count_nonzero(info["probs"].triu(1)), 0)

    @torch.no_grad()
    def test_query_alignment_and_no_leakage(self):
        model = Network("recall", 64, 2).double()
        ids, labels = batch("recall", 12, 256, self.rng, "cpu")
        x = model.encode(ids)
        torch.testing.assert_close(x.norm(dim=-1), torch.ones_like(x[:, :, 0]))
        torch.testing.assert_close(x.mean(-1), torch.zeros_like(x[:, :, 0]))
        _, info = model.layers[0](x, "standard", audit=True)
        picked = info["probs"][:, -1].argmax(-1)
        torch.testing.assert_close(ids.gather(1, picked[:, None])[:, 0], VALUE+labels)
        torch.testing.assert_close(ids.gather(1, picked[:, None]-1)[:, 0], ids[:, -1])
        other = ids.clone()
        other[:, -1] = (ids[:, -1]+1) % 256
        torch.testing.assert_close(model.encode(other)[:, :-1], x[:, :-1])
        changed = ids.clone()
        changed[:, 2::4] = VALUE + (ids[:, 2::4]-VALUE+3) % 16
        torch.testing.assert_close(model.encode(changed)[:, -1], x[:, -1])

    def test_gradient_includes_scale(self):
        layer = Block(16, 1).double()
        x = unit(torch.randn(1, 5, 16, dtype=torch.double))
        p = layer.qkv.weight
        with torch.no_grad():
            p[:16] *= 2
        target = torch.randn_like(x)
        (layer(x, "guo") * target).sum().backward()
        original = p.detach().clone()
        direction = torch.zeros_like(p)
        direction[:16] = original[:16]
        analytical = (p.grad*direction).sum().item()
        self.assertGreater(abs(analytical), 1e-8)
        with torch.no_grad():
            def probe(t):
                p.copy_(original + t*direction)
                return (layer(x, "guo") * target).sum().item()
            approx = (probe(1e-5)-probe(-1e-5)) / 2e-5
        self.assertAlmostEqual(analytical, approx, delta=1e-8)

    def test_sign_and_singularity(self):
        x = unit(torch.randn(2, 64, dtype=torch.double))
        l2, trace = distances(x, -x)
        torch.testing.assert_close(l2, torch.full_like(l2, 2))
        torch.testing.assert_close(trace, torch.zeros_like(trace))
        self.assertFalse(torch.isfinite(unit(torch.ones(3, 8))).all())
        with self.assertRaises(ArithmeticError):
            validate(["mean_gamma1_min"], np.zeros((1, 1, 1)), 256)

    def test_frozen_audit_and_training(self):
        for task in ("recall", "count"):
            ids, labels = batch(task, 5, 64, self.rng, "cpu")
            for law in ("guo", "standard"):
                model = Network(task, 64, 3)
                opt = torch.optim.AdamW(model.parameters(), lr=.001)
                loss = torch.nn.functional.cross_entropy(model(ids, law), labels)
                loss.backward()
                for p in model.parameters():
                    self.assertTrue(torch.isfinite(p.grad).all())
                opt.step()
                fp32 = predict(model, ids, size=2)
                columns, stats, logits = audit(model.double(), ids)
                self.assertEqual(stats.shape, (5, 3, len(columns)))
                self.assertEqual(len(set(columns)), len(columns))
                np.testing.assert_allclose(fp32, logits, atol=4e-6)
                ix = list(columns).index
                for mode in ("taylor", "mean"):
                    np.testing.assert_allclose(stats[:, 0, ix(mode+"_l2_max")],
                                               stats[:, 0, ix(mode+"_fixed_hidden_l2_max")])
        self.assertEqual(len(set(design())), 216)


if __name__ == "__main__":
    unittest.main()
