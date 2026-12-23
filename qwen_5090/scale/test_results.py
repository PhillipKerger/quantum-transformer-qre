"""Cross-check the published tables with the paired per-book archives."""
import csv
import json
from pathlib import Path
import unittest

import numpy as np

if __package__:
    from .design import GRID, LENGTHS, SWEEP
else:
    from design import GRID, LENGTHS, SWEEP

DIR = Path(__file__).resolve().parent / "results"


def table(name, key="mode"):
    with (DIR/name).open() as f:
        return {(int(r["n"]), r[key]): r for r in csv.DictReader(f)}


class ResultTests(unittest.TestCase):
    def test_book_means(self):
        quality = table("quality.csv")
        resource = table("resources.csv")
        self.assertEqual(set(quality), set(resource))
        self.assertEqual(len(quality), len(SWEEP)*len(GRID) + 2*(len(LENGTHS)-len(SWEEP)))
        bootstrap = json.loads((DIR/"bootstrap.json").read_text())
        z = bootstrap["joint_multiplier"]
        self.assertEqual(tuple(bootstrap["lengths"]), LENGTHS)
        for n in LENGTHS:
            with np.load(DIR/f"quality_{n}.npz") as a:
                fields = list(a["columns"])
                for mode, x in zip(a["modes"], a["values"], strict=True):
                    row = quality[n, mode]
                    exact = x[..., fields.index("nll")]
                    self.assertAlmostEqual(float(row["mean_minus_exact"]), (a["mean_nll"]-exact).mean())
                    self.assertAlmostEqual(float(row["delta_native"]), (exact-a["native_nll"]).mean())
                    if mode != "native" or n in SWEEP:
                        delta = x[..., fields.index("delta_linear")]
                        self.assertAlmostEqual(float(row["linear_nll"]), (exact-delta).mean())
                        tv = x[..., fields.index("tv_linear")].mean(1)
                        self.assertEqual(len(tv), 32)
                        self.assertAlmostEqual(float(row["tv_linear_joint_hi"]),
                                               tv.mean()+z*tv.std(ddof=1)/np.sqrt(32))
                    self.assertEqual(int(resource[n, mode]["rows"]), 32*36*32)

    def test_state_storage(self):
        # 36 layers, 32 queries, 8 KV heads, 128 dimensions and four bytes per float.
        times = table("timings.csv", "kind")
        scale = 36*4/2**20
        prefix = 32+8+8
        for n in LENGTHS:
            for kind, elements in (("exact", 2*n*8*128 + prefix),
                                   ("linear", 8*(128*128+2*128) + prefix),
                                   ("mean", 8*128)):
                r = times[n, kind]
                self.assertAlmostEqual(float(r["cache_mib"]), scale*elements)
                self.assertLessEqual(float(r["max_tv"]), .001)
