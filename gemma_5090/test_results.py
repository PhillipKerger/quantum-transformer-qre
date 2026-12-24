"""Check published GPU archives and reproduce the paired book summaries on CPU."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

if __package__:
    from .report import summarize
    from .tables import tables, read, LENGTHS, SWEEP, GRID
else:
    from report import summarize
    from tables import tables, read, LENGTHS, SWEEP, GRID


SRC = Path(__file__).resolve().parent/"results"


class Archives(unittest.TestCase):
    def test_measures(self):
        info = json.loads((SRC/"run.json").read_text())
        self.assertEqual(info["checkpoint"],"google/gemma-4-E4B")
        manifest = (SRC/"anchors.csv").read_text(encoding="utf8").encode("utf8")
        self.assertEqual(info["anchors_sha256"],hashlib.sha256(manifest).hexdigest())
        self.assertEqual(info["lookup_rows"],28444)
        self.assertEqual([int(k) for k in info["lengths"]],list(LENGTHS))
        for n in LENGTHS:
            modes = GRID if n in SWEEP else ("norm","native")
            with np.load(SRC/f"quality_{n}.npz") as f:
                self.assertEqual(tuple(f["modes"]), modes)
                np.testing.assert_array_equal(f["windows"], ([512]*5+[0])*7)
                self.assertEqual(f["native_nll"].shape,(32,16))
            with np.load(SRC/f"rows_{n}.npz") as f:
                self.assertEqual(f["stats"].shape,(len(modes),32,42,8,10))
        trials = read(SRC/"benchmark.csv")
        self.assertEqual(len(trials),63)
        self.assertLess(max(float(r["max_tv"]) for r in trials),.001)
        checks = json.loads((SRC/"validation.json").read_text())
        for row in checks["native_parity"]+checks["explicit_fp64"]:
            self.assertLess(row["max_tv"],.001)

    def test_report(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            for path in [*SRC.glob("*.npz"),SRC/"anchors.csv",SRC/"benchmark.csv"]:
                shutil.copyfile(path,out/path.name)
            records,diag = summarize(out)
            self.assertEqual((len(records),len(diag)),(44,88))
            tables(out)
            for file in ("quality.csv","resources.csv","diagnostics.csv","paired_lengths.csv","timings.csv"):
                old, new = read(SRC/file),read(out/file)
                self.assertEqual(len(old),len(new))
                for left,right in zip(old,new,strict=True):
                    self.assertEqual(left.keys(),right.keys())
                    for k,val in right.items():
                        if left[k] != val:
                            self.assertAlmostEqual(float(left[k]),float(val),delta=1e-9*max(1,abs(float(val))))
            for file in ("lengths.tex","sweep.tex"):
                self.assertEqual((SRC/file).read_text(),(out/file).read_text())


if __name__ == "__main__":
    unittest.main()
