"""Small CPU-only checks of paired inference and window-specific estimates."""
import csv
import json
from math import cosh, e, exp, log, sqrt, tanh
from pathlib import Path
import tempfile
import unittest

import numpy as np

if __package__:
    from . import report
else:
    import report


def fixture(folder, n, books):
    """Two sliding layers and one global layer. Every score row alternates ±z."""
    labels = dict(n=n, books=books, modes=["norm", "native"], windows=[512, 0, 512],
                  head_dim=256, global_head_dim=512)
    b = len(books)
    stats = np.empty((2, b, 3, 2, len(report.FIELDS)))
    groups = np.empty((2, b, 2, 3, len(report.METRICS)))
    for g, (keys, z, layers) in enumerate([(min(n, 512), .01, [0, 2]), (n, .02, [1])]):
        log_z = log(keys*cosh(z))
        for j, ratio in enumerate((.5, 1.)):
            stats[j, :, layers] = [-z, z, log_z, 2*z, log_z-z*tanh(z), exp(z-log_z),
                                   2*ratio, ratio, log_z, log(keys)]
            groups[j, :, g] = [tanh(z)/2, (z-tanh(z))/2, 0., 0., z*sqrt(keys), 0., 1-z,
                               ratio, (e-2)*exp(1/sqrt(keys))/keys]
    diag = np.stack([(2*groups[:, :, 0, 0]+groups[:, :, 1, 0])/3,
                     groups[..., 1, :].max(2), groups[..., 2, :].min(2)], axis=2)
    loss = np.array([{"A": 1., "B": 8., "C": 3.}[k] for k in books])[:, None]
    native = np.ones((b, 16))
    v = np.zeros((2, b, 16, len(report.COLUMNS)))
    v[0, ..., 0], v[0, ..., 1], v[0, ..., 2] = native+loss, loss, .6
    v[1, ..., 0], v[1, ..., 3] = native, 1
    v[..., 5] = v[..., 0]-(native+.5)
    v[0, ..., 9], v[0, ..., 10] = -.02, .003
    v[1, ..., -4:] = np.nan
    np.savez(folder/f"rows_{n}.npz", **labels, stats=stats, fields=report.FIELDS)
    np.savez(folder/f"quality_{n}.npz", **labels, values=v, columns=report.COLUMNS,
             native_nll=native, mean_nll=native+.5, diag=diag, group_diag=groups,
             groups=report.GROUPS, metrics=report.METRICS, reductions=["mean", "max", "min"])


class ReportTests(unittest.TestCase):
    def test_common_cohort_and_visible_keys(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            fixture(folder, 256, ["A", "B", "C"])
            fixture(folder, 1024, ["A", "C"])
            rows, diagnostics = report.summarize(folder)
            with (folder/"resources.csv").open() as f:
                costs = list(csv.DictReader(f))
            audit = json.loads((folder/"bootstrap.json").read_text())
        self.assertEqual(audit["books"], ["A", "C"])
        self.assertEqual(audit["eligible_books"], {"256": 3, "1024": 2})
        self.assertEqual((len(rows), len(diagnostics), len(costs)), (4, 8, 8))
        for row in rows[::2]:
            self.assertEqual(row["targets"], 32)
            self.assertEqual(row["delta_native"], 2.)
            self.assertAlmostEqual(row["linear_minus_exact"], .02)
            self.assertAlmostEqual(row["mean_minus_exact"], -1.5)
            self.assertAlmostEqual(row["local_mean_tv"], (2*tanh(.01)+tanh(.02))/6)
            self.assertAlmostEqual(row["delta_native_joint_hi"], 2+audit["joint_multiplier"])
        for cost, d in zip(costs, diagnostics, strict=True):
            local = cost["group"] == "local"
            keys = min(d["n"], 512) if local else d["n"]
            width = 256 if local else 512
            z = .01 if local else .02
            self.assertEqual(int(cost["keys"]), keys)
            self.assertEqual(int(cost["head_dim"]), width)
            self.assertEqual(d["head_dim"], width)
            self.assertEqual(int(cost["rows"]), 8 if local else 4)
            self.assertAlmostEqual(float(cost["pmax_median"]), exp(z)/(keys*cosh(z)))
            expected = report.resources.centered(keys, np.array([2*z]), log(keys),
                                                 log(keys*cosh(z)), width=width)
            self.assertAlmostEqual(float(cost["log10_loader_ccx_median"]),
                                   expected["log10_loader_ccx"][0])
            if d["mode"] == "norm":
                self.assertAlmostEqual(d["taylor_tv_bound"], (e-2)*exp(1/sqrt(keys))/keys)

    def test_pilot_and_reordered_books(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            fixture(folder, 32, ["A", "C"])
            fixture(folder, 64, ["C"])
            rows, _ = report.summarize(folder)
            self.assertEqual(rows[0]["delta_native"], 3.)
            self.assertNotIn("native_pass", rows[0])
            self.assertNotIn("delta_native_lo", rows[0])
            fixture(folder, 64, ["C", "A"])
            with self.assertRaisesRegex(ValueError, "nested"):
                report.summarize(folder)


if __name__ == "__main__":
    unittest.main()
