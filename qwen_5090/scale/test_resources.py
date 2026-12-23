"""CPU-only regression checks. Run python -m unittest qwen_5090.scale.test_resources."""
import csv
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

if __package__:
    from .resources import EPS, centered, summarize, write_summary
else:
    from resources import EPS, centered, summarize, write_summary


def rows(n=256):
    # Alternating centered scores -2 and +2 have group means zero, raw offset 3.
    log_n = math.log(n)
    z = log_n + math.log(math.cosh(2))
    record = [-2, 2, z, 10, z - 2 * math.tanh(2), math.exp(2-z),
              1e3, 0.1, z + 3, log_n]
    return np.broadcast_to(record, (2, 36, 32, 10)).copy()


class ResourceTest(unittest.TestCase):
    def test_width_and_fixed_point_formula(self):
        result = summarize(256, "test", rows())
        self.assertEqual(result["degree_median"], 14)
        self.assertEqual(result["angle_bits_max"], 26)
        delta = 10 * 15 * math.pi / 2**26
        a = math.exp(-(10 + delta)/2) * (1 - EPS/4) / 2
        length = math.ceil(math.acosh(4/EPS) / math.atanh(a)) | 1
        self.assertAlmostEqual(result["log10_L_median"], math.log10(length))
        self.assertAlmostEqual(result["log10_calls_median"], math.log10(length * 15))
        self.assertGreater(result["log10_calls_median"], result["log10_measured_calls_median"])
        # SelectSwap widths 4,4,8,8,16,16,16,16 for 8 tables and 512 clean wires.
        loader = length * (15 * 13056 + 416)
        self.assertAlmostEqual(result["log10_loader_ccx_median"], math.log10(loader))
        self.assertAlmostEqual(result["log10_book_loader_ccx_median"], math.log10(1152 * loader))

    def test_extreme_head_and_matrix_stay_in_log_space(self):
        stats = rows()
        stats[:, 0, 0, 3] = 1e4
        stats[..., 6] = 1e8
        result = summarize(256, "test", stats)
        self.assertEqual(result["angle_bits_max"], 31)
        self.assertGreater(result["log10_matrix_calls_median"], 1e7)
        self.assertTrue(np.isfinite(result["log10_matrix_qsvt_calls_median"]))
        largest = centered(256, np.array([1e4]), math.log(256), stats[0, 0, 0, 2])
        self.assertAlmostEqual(result["log10_book_loader_ccx_median"],
                               largest["log10_loader_ccx"][0])

    def test_small_scores_and_raw_shift(self):
        stats = rows()
        stats[..., 8] -= 3
        before = summarize(256, "test", stats)
        after = summarize(256, "test", rows())
        self.assertEqual(before["log10_calls_median"], after["log10_calls_median"])
        self.assertAlmostEqual(before["log10_matrix_L_median"] - after["log10_matrix_L_median"],
                               1.5 / math.log(10))
        flat = np.array([-1e-6, 1e-6, math.log(16384), 2e-6, math.log(16384),
                         1/16384, 1, 1e-9, math.log(16384), math.log(16384)], dtype=np.float32)
        out = summarize(16384, "norm", np.broadcast_to(flat, stats.shape))
        self.assertTrue(np.isfinite(out["log10_extrema_calls_median"]))

    def test_bad_bounds_rejected(self):
        for index, value in ((2, np.nan), (3, 1), (9, 12)):
            stats = rows()
            stats[0, 0, 0, index] = value
            with self.assertRaises(ValueError):
                summarize(256, "bad", stats)

    def test_csv(self):
        with tempfile.TemporaryDirectory() as dirname:
            results = Path(dirname)
            for n in (1024, 256):
                np.savez(results / f"rows_{n}.npz", n=n, modes=["norm", "native"],
                         stats=np.stack([rows(n)] * 2))
            write_summary(results)
            with (results / "resources.csv").open(encoding="utf-8") as stream:
                table = list(csv.DictReader(stream))
        self.assertEqual([(int(r["n"]), r["mode"]) for r in table],
                         [(256, "norm"), (256, "native"), (1024, "norm"), (1024, "native")])
        self.assertTrue(all(int(r["rows"]) == 2304 for r in table))


if __name__ == "__main__":
    unittest.main()
