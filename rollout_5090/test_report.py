"""Oracle, resume and complete synthetic data tests for the published statistics."""
from itertools import product
import tempfile
import unittest

import numpy as np

from .prompts import HASHES
from .report import FAMILIES, LENGTHS, HERE, extract, load_rows, rows, summarize, table
from .run import save, uniforms, validate


class Reports(unittest.TestCase):
    def test_path_estimands(self):
        # Enumerate exact trajectory probabilities. The second conditional
        # distribution depends on the first sampled token.
        p = np.array([[.3, .7], [.1, .9], [.8, .2]])
        q = np.array([[.5, .5], [.4, .6], [.7, .3]])
        terms = []
        for a, b in product(range(2), repeat=2):
            rec = np.zeros((1024, 2, 1, 6))
            rec[:, :, :, 0] = 1
            rec[2, :, :, 0] = 0
            rec[:, :, :, 4] = 1
            for t, (i, x) in enumerate(((0, a), (a+1, b))):
                llr = np.log(q[i, x] / p[i, x])
                rec[t, :, :, 1] = np.abs(p[i]-q[i]).sum() / 2
                rec[t, :, :, 2] = (p[i] * np.log(p[i] / q[i])).sum()
                rec[t, :, :, 3] = min(llr, 0)
                rec[t, :, :, 5] = llr
            distinct = np.array([[2], [2], [2]])
            validate(rec, distinct, 1024, 1)
            meta = dict(family="qwen", n=1024, steps=1024, batch=1, start=0)
            r = list(rows(meta, rec, distinct))[1]
            self.assertEqual(r["horizon"], 16)
            self.assertEqual(r["first_mismatch"], 3)
            self.assertEqual(r["greedy_prefix"], 2)
            self.assertEqual(r["greedy_match"], 15/16)
            terms.append([p[0, a] * p[a+1, b], q[0, a] * q[a+1, b],
                          r["path_tv"], r["coupled_survival"], r["path_kl"]])
        P, Q, direct, coupled, path_kl = np.array(terms).T
        self.assertAlmostEqual(P @ direct, abs(P-Q).sum() / 2)
        self.assertAlmostEqual(P @ path_kl, P @ np.log(P/Q))
        self.assertLess(P @ direct, 1 - P @ coupled)

    def test_resume_stream(self):
        full = uniforms("qwen", "test", 4096, 0, 8, 64)
        parts = [uniforms("qwen", "test", 4096, i, 2, 16) for i in range(0, 8, 2)]
        np.testing.assert_array_equal(full[:16], np.concatenate(parts, axis=1))

    def test_complete(self):
        tmp = HERE.parent / "tmp"
        tmp.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp) as path:
            work = tmp / path
            for family in FAMILIES:
                directory = work / "test" / family
                directory.mkdir(parents=True)
                for n in LENGTHS:
                    for i in range(0, 64, 8):
                        meta = dict(family=family, n=n, split="test", steps=1024, batch=8,
                                    start=i, prompts=HASHES[f"{family}_test"])
                        rec = np.zeros((1024, 2, 8, 6))
                        rec[:, :, :, 0] = rec[:, :, :, 4] = 1
                        # Both prompts from one book disagree in the mean arm.
                        if i == 0:
                            rec[18, 1, :2, 0] = 0
                        checks = [dict(max_tv=0., mean_tv=0., law=law, first=end-7, last=end,
                                       path=role) for law in ("exact", "linear", "mean")
                                  for role in ("greedy", "sample") for end in (10, 1024)] if i == 0 else []
                        save(directory / f"n{n}_batch{i:02}.npz", meta, rec,
                             np.ones((3, 8)), {}, checks)
            extract(work, work)
            groups = load_rows(work / "paths.csv")
            self.assertEqual(len(groups), 56)
            summary, paired = summarize(work / "paths.csv")
            self.assertEqual(len(summary), 56)
            self.assertEqual(len(paired), 28)
            self.assertEqual(summary[-1]["greedy_survivors"], 62)
            self.assertEqual(summary[-1]["greedy_survival_hi"], 1)
            self.assertEqual(paired[-1]["greedy_survival"], 1/32)
            self.assertIn("62/64", table(summary))
