import math
import unittest
import numpy as np

from mean_pooling import (
    attention_row, block_error_certificate, cancellation_example, gelu,
    layernorm_certificate, l2_softmax_bound, mean_row_from_embeddings,
    norm_tv_bound, paper_scale, prefix_mean_rows, range_tv_bound, softmax,
    transformer_row, unit_centered_layernorm,
)


class MeanPoolingTests(unittest.TestCase):
    def test_shift_invariance(self):
        z = np.array([-1., 0., 0.3, 0.7])
        np.testing.assert_allclose(softmax(z), softmax(z + 1234), atol=1e-13)

    def test_one_allowed_key_is_exact(self):
        rng = np.random.default_rng(1)
        s, w = rng.normal(size=(5, 3)), np.eye(3)
        r = attention_row(s, w, w, w, 0, paper_scale(s, w, w), causal=True)
        self.assertEqual(r["tv"], 0.)
        self.assertEqual(r["range_tv_bound"], 0.)
        np.testing.assert_array_equal(r["output"], r["mean"])

    def test_centered_norm_bounds_random_and_adversarial(self):
        rng = np.random.default_rng(2)
        for m in [2, 3, 8, 64, 256]:
            for rho in [0., 0.01, 0.5, 1., 3.]:
                for _ in range(15):
                    z = rng.normal(size=m)
                    z -= z.mean()
                    z *= rho / np.linalg.norm(z)
                    p = softmax(z)
                    diff = p - 1 / m
                    self.assertLessEqual(np.linalg.norm(diff), l2_softmax_bound(rho, m) + 2e-14)
                    self.assertLessEqual(np.abs(diff).sum() / 2, norm_tv_bound(rho, m) + 2e-14)

    def test_range_bound_random_and_extreme(self):
        rng = np.random.default_rng(3)
        for m in [2, 5, 64, 2048]:
            for scale in [0.001, 1., 10., 1000.]:
                for _ in range(10):
                    z = rng.normal(size=m) * scale
                    p = softmax(z)
                    tv = np.abs(p - 1 / m).sum() / 2
                    self.assertLessEqual(tv, range_tv_bound(np.ptp(z), m) + 2e-14)

    def test_range_bound_is_approached_by_endpoint_mixture(self):
        # Endpoint fraction minimizing the mean-weight bound: 1/(exp(R/2)+1).
        m, R = 100_000, 2.0
        k = round(m / (math.exp(R / 2) + 1))
        z = np.r_[np.zeros(m - k), np.full(k, R)]
        tv = np.abs(softmax(z) - 1 / m).sum() / 2
        self.assertLess(abs(tv - math.tanh(R / 4)), 1e-9)

    def test_general_norm_rate_has_matching_balanced_family(self):
        for m in [4, 16, 256, 2048]:
            z = np.tile([-1., 1.], m // 2) / math.sqrt(m)
            tv = np.abs(softmax(z) - 1 / m).sum() / 2
            self.assertAlmostEqual(tv, 0.5 * math.tanh(1 / math.sqrt(m)), places=13)
            self.assertGreater(tv * math.sqrt(m), 0.45)

    def test_factorized_unit_rows_obey_inverse_N_rate(self):
        rng = np.random.default_rng(4)
        for n in [8, 64, 256]:
            d = 7
            s = rng.normal(size=(n, d)); s /= np.linalg.norm(s, axis=1)[:, None]
            weights = [rng.normal(size=(d, d)) for _ in range(3)]
            weights = [w / np.linalg.norm(w, "fro") for w in weights]
            for j in [0, n // 2, n - 1]:
                for causal in [False, True]:
                    r = attention_row(s, *weights, j, float(n), causal)
                    self.assertLessEqual(r["tv"], math.tanh(1 / (2 * n)) + 2e-14)
                    self.assertLessEqual(r["abs_output_error"], 2 * math.tanh(1 / (2 * n)) + 2e-14)

    def test_inverse_N_order_is_attainable(self):
        for n in [16, 64, 256]:
            s = np.tile(np.array([[-1., 0.], [1., 0.]]), (n // 2, 1))
            w = np.diag([1., 0.])
            r = attention_row(s, w, w, w, n - 1, float(n), True)
            self.assertAlmostEqual(r["tv"], 0.5 * math.tanh(1 / n), places=13)
            self.assertAlmostEqual(r["abs_output_error"], math.tanh(1 / n), places=13)

    def test_value_output_bounds_and_translation_invariance(self):
        rng = np.random.default_rng(5)
        s = rng.normal(size=(35, 9))
        wq, wk, wv = [rng.normal(size=(9, 9)) for _ in range(3)]
        r = attention_row(s, wq, wk, wv, 20, paper_scale(s, wq, wk), True, beta=10)
        for key in ["radius_output_bound", "factor_output_bound", "spectral_output_bound"]:
            self.assertLessEqual(r["abs_output_error"], r[key] + 1e-12)
        translated = r["values"] + np.arange(9) * 100
        error = np.linalg.norm(r["probabilities"] @ translated - translated.mean(axis=0))
        self.assertAlmostEqual(error, r["abs_output_error"], places=11)

    def test_causal_mean_is_prefix_not_global(self):
        s = np.array([[1., 0.], [3., 1.], [1000., -1000.]])
        w = np.eye(2)
        np.testing.assert_allclose(mean_row_from_embeddings(s, w, 1, True), [2., 0.5])
        self.assertFalse(np.allclose(s.mean(axis=0), [2., 0.5]))

    def test_factorized_and_prefix_implementations_match_direct_values(self):
        rng = np.random.default_rng(6)
        s, w = rng.normal(size=(45, 8)), rng.normal(size=(8, 5))
        prefix = prefix_mean_rows(s, w)
        for j in [0, 7, 44]:
            expected = (s[:j + 1] @ w).mean(axis=0)
            np.testing.assert_allclose(prefix[j], expected, atol=1e-14)
            np.testing.assert_allclose(mean_row_from_embeddings(s, w, j, True), expected, atol=1e-14)

    def test_layernorm_certificate_with_conditioned_residual(self):
        rng = np.random.default_rng(7)
        for _ in range(100):
            h = rng.normal(size=16)
            perturbation = rng.normal(size=16) * 1e-3
            cert = layernorm_certificate(h, np.linalg.norm(perturbation))
            error = np.linalg.norm(unit_centered_layernorm(h) - unit_centered_layernorm(h + perturbation))
            self.assertTrue(cert["nonzero_surrogate_certified"])
            self.assertLessEqual(error, cert["state_error_bound"] + 1e-13)

    def test_full_block_certificate(self):
        rng = np.random.default_rng(8)
        for _ in range(30):
            n, d = 32, 8
            s = rng.normal(size=(n, d)); s /= np.linalg.norm(s, axis=1)[:, None]
            wq, wk, wv = [rng.normal(size=(d, d)) / d for _ in range(3)]
            m1, m2 = rng.normal(size=(d, 2 * d)) / (2 * d), rng.normal(size=(2 * d, d)) / (2 * d)
            alpha = paper_scale(s, wq, wk)
            exact = transformer_row(s, wq, wk, wv, m1, m2, n - 1, alpha)
            mean = transformer_row(s, wq, wk, wv, m1, m2, n - 1, alpha, use_mean=True)
            cert = block_error_certificate(exact, m1, m2, exact["attention_error"])
            self.assertTrue(cert["certified"])
            self.assertLessEqual(np.linalg.norm(exact["output"] - mean["output"]), cert["bound"] + 1e-12)

    def test_cancellation_refutes_unconditional_state_closeness(self):
        r = cancellation_example(256)
        self.assertLess(r["tv"], 0.001)
        self.assertLess(r["attention_error"], 4e-5)
        self.assertGreater(r["final_state_trace_distance"], 0.999)
        self.assertGreater(r["final_state_l2_error"], 1.4)
        self.assertLessEqual(r["wv_frobenius_norm"], 1.)
        self.assertLess(r["max_row_norm_error"], 1e-14)
        self.assertFalse(r["certificate"]["certified"])

    def test_temperature_scaling_is_not_a_universal_lower_bound(self):
        # Purely classical softmax identity, no claim about an optimal quantum circuit.
        x = np.array([-0.2, 0., 0.2])
        self.assertLess(np.abs(softmax(x) - 1 / 3).sum(), np.abs(softmax(10 * x) - 1 / 3).sum())

    def test_gelu_derivative_conservative_constant(self):
        x = np.linspace(-8, 8, 1001)
        derivative = 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2))) + x * np.exp(-x*x/2) / math.sqrt(2*math.pi)
        self.assertLessEqual(np.max(np.abs(derivative)), 1 + 1 / math.sqrt(2 * math.pi * math.e))
        np.testing.assert_allclose(gelu(np.array([0.])), [0.])

    def test_invalid_inputs_are_rejected(self):
        for x in [np.array([]), np.array([np.inf]), np.array([[1., 2.]])]:
            with self.assertRaises(ValueError):
                softmax(x)
        with self.assertRaises(ValueError):
            unit_centered_layernorm(np.ones(4))
        with self.assertRaises(ValueError):
            range_tv_bound(-1., 2)


if __name__ == "__main__":
    unittest.main()
