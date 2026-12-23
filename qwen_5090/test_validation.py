"""CPU-only regression checks against the three published validation archives."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

if __package__:
    from . import validation
else:
    import validation


class ValidationTest(unittest.TestCase):
    def setUp(self):
        with np.load(validation.ORIGINAL / "smol.npz") as archive:
            self.docs = archive["docs"]
        # Synthetic paired runs with identical article means and a failing TV.
        self.data = dict(
            docs=self.docs.copy(),
            pred=np.tile([[.12, .02, 1.], [-.10, .10, 0.]], (64, 1, 1)),
            bounds=np.tile([6., 1., -1.], (64, 36, 32, 1)),
        )

    def test_replay_and_append(self):
        with tempfile.TemporaryDirectory() as folder:
            results = Path(folder)
            np.savez_compressed(results / "qwen3_4b_validation.npz", **self.data)
            validation.generate(results)
            with (results / "validation.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["model"] for r in rows], ["pythia", "opt", "smol", "qwen3_4b"])
            q = rows[-1]
            self.assertAlmostEqual(float(q["hi"]), .01)
            self.assertAlmostEqual(float(q["hiTV"]), .06)
            self.assertEqual(q["pass"], "0")
            self.assertEqual(int(q["old_sqrt_gtN"]), 64 * 36 * 32)
            self.assertEqual(int(q["new_sqrt_gtN"]), 0)
            self.assertIn("Qwen3-4B-Base", (results / "validation.md").read_text(encoding="utf-8"))
            tex = (results / "validation.tex").read_text(encoding="utf-8")
            self.assertIn(r"Pythia-160M & 0.00002 & 0.01334 & 0.02620 & 0.02953 & 96.88\%", tex)
            self.assertIn(r"Qwen3-4B-Base & 0.01000 & 0.01000 & 0.06000 & 0.06000 & 50.00\%", tex)

    def test_reject_changed_target(self):
        self.data["docs"][0, 2] = "0"
        with self.assertRaisesRegex(ValueError, "target offsets"):
            validation.summarize("qwen3_4b", self.data, self.docs)

    def test_reject_invalid_envelope(self):
        self.data["bounds"][0, 0, 0, 1] = -2
        with self.assertRaisesRegex(ValueError, "inconsistent rejection bounds"):
            validation.summarize("qwen3_4b", self.data, self.docs)


if __name__ == "__main__":
    unittest.main()
