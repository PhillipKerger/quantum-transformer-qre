"""Cross-check the checked-in tables against all archived outcomes (NumPy only)."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

if __package__:
    from . import report
else:
    import report

RESULTS = Path(__file__).resolve().parent/"results"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


class Reports(unittest.TestCase):
    def test_tables(self):
        self.assertEqual(len(list((RESULTS/"raw").glob("*.npz"))), 60)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            # Replay the calculations without modifying the archived outputs.
            summary = report.summarize(RESULTS, output=out)
            report.tables(out, summary)
            for file in out.iterdir():
                with self.subTest(file=file.name):
                    if file.suffix == ".tex":
                        self.assertEqual(file.read_text(), (RESULTS/file.name).read_text())
                        continue
                    saved, new = read(RESULTS/file.name), read(file)
                    self.assertEqual(len(saved), len(new))
                    for s, n in zip(saved, new, strict=True):
                        self.assertEqual(s.keys(), n.keys())
                        for k, val in s.items():
                            if val != n[k]:
                                self.assertAlmostEqual(float(n[k]), float(val), delta=1e-9*max(1,abs(float(val))))
        self.assertEqual(len(summary), 420)

    def test_observations(self):
        runs = read(RESULTS/"runs.csv")
        self.assertEqual(len(runs), 60)
        self.assertEqual(len({r["final_sha256"] for r in runs}), 60)
        self.assertEqual(sum(int(r["tokens"]) for r in runs if r["task"]=="lm"), 1207959552)
        by_key = {(r["task"],r["trained"],r["inference"],int(r["n"])): r
                  for r in read(RESULTS/"summary.csv")}
        for tr in report.TRAIN:
            native = by_key["lm",tr,tr,256]
            self.assertEqual(int(native["observations"]), 322009)
            self.assertEqual(float(native["tv_trained"]), 0.)
            self.assertEqual(float(native["match_trained"]), 1.)
        # Compute the main paired contrast directly, using all targets.
        losses = []
        for seed in report.SEEDS:
            pair = []
            for mode in ("guo", "standard"):
                with np.load(RESULTS/"raw"/f"lm_{mode}_{seed}.npz") as f:
                    self.assertEqual(json.loads(str(f["run"]))["mode"], mode)
                    sel = list(f["modes"]).index(mode)
                    pair.append(f["values_256"][sel,:,0].sum()/322009)
            losses.append(pair[0]-pair[1])
        contrast = read(RESULTS/"paired.csv")[0]
        self.assertAlmostEqual(np.mean(losses), float(contrast["estimate"]), places=11)


if __name__ == "__main__":
    unittest.main()
