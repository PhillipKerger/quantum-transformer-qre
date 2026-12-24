"""Small synthetic checks for report estimands and duplicate handling."""
import unittest

import numpy as np

from guo_5090.plan import SEEDS, TRAIN
from guo_5090.report import MODES, probabilities, scores, sensitivity, summarize


class Reports(unittest.TestCase):
    def test_conditional_metrics(self):
        z = np.array([[[2., 1.], [1., 2.], [2., 1.], [1., 2.]],
                      [[1., 2.], [1., 2.], [1., 2.], [2., 1.]]])
        data = dict(logits=z, labels=np.array([0, 1]), audit_logits=z.copy())
        rows = list(scores(dict(train="standard"), data))
        self.assertEqual(len(rows), len(MODES))
        g, m, t, s = rows
        self.assertEqual(g["accuracy"], 1.)
        self.assertAlmostEqual(g["nll"], np.log1p(np.exp(-1.)))
        self.assertEqual(m["flip_to_guo"], .5)
        self.assertEqual(t["precision_tv"], 0.)
        self.assertEqual(s["flip_to_native"], 0.)
        self.assertEqual(s["flip_to_guo"], 1.)
        self.assertAlmostEqual(s["tv_to_guo"], np.tanh(.5))
        _, logp = probabilities(np.array([2000., -2000.]))
        self.assertEqual(logp[1], -4000.)

    def test_fp64_trajectory_columns(self):
        columns = ["guo_max_abs_score", "guo_row_tv_max", "denominator"]
        for mode in MODES:
            columns.extend(mode+"_"+c for c in ("gamma1_min", "gamma2_min",
               "trace_last", "infidelity_mean", "l2_last", "trace_mean", "l2_mean",
               "trace_max", "l2_max", "fixed_tv_max", "fixed_attn_l2_max", "fixed_hidden_l2_max"))
        s = np.ones((3, 4, len(columns)))
        s[:, -1, columns.index("mean_trace_last")] = [0., .5, 1.]
        s[2, 1, columns.index("mean_gamma1_min")] = .01
        z = np.zeros((3, 4, 8))
        data = dict(stats=s, columns=columns, init_stats=s, audit_logits=z, init_logits=z)
        first = list(sensitivity(dict(train="guo"), data))
        second = list(sensitivity(dict(train="standard"), data))
        self.assertEqual(len(first)+len(second), 9)
        self.assertEqual(first[0]["train"], "initial")
        self.assertEqual(first[3]["train"], "guo")
        self.assertEqual(second[0]["train"], "standard")
        m = second[0]
        self.assertEqual(m["trace"], .5)
        self.assertEqual(m["infidelity"], 1.25/3)
        self.assertEqual(m["swap_gamma1_at_worst_episode"], .01)
        self.assertEqual(m["worst_final_episode"], 2)

    def test_seed_aggregation(self):
        pred, dyn = [], []
        for law in TRAIN:
            for seed in SEEDS:
                for mode in MODES:
                    meta = dict(task="count", width=256, depth=32, train=law, seed=seed, inference=mode)
                    pred.append(dict(**meta, accuracy=float(law == mode), nll=seed-SEEDS[0], precision_tv=0.))
                    dyn.append(dict(**meta, trace=0., l2=0., tv_to_guo=0., infidelity=0., flip_to_guo=0.))
        a, b = list(summarize(pred, dyn))
        self.assertEqual(a["accuracy"], 1.)
        self.assertEqual(b["guo_accuracy"], 0.)
        self.assertEqual(a["nll"], 1.)
        self.assertEqual(a["nll_min"], 0.)
        self.assertEqual(a["nll_max"], 2.)
        with self.assertRaises(ValueError):
            list(summarize(pred[1:], dyn))


if __name__ == "__main__":
    unittest.main()
