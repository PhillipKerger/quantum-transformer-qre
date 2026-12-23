"""Reproduce Sane's original tables without downloading checkpoints or using a GPU."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

if __package__:
    from . import sweep
else:
    import sweep


def read_csv(path):
    with path.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


class SweepTests(unittest.TestCase):
    def compare_table(self, computed, published, unavailable):
        for row, ref in zip(computed, published, strict=True):
            self.assertEqual(list(row), list(ref))
            for name, value in row.items():
                if name in unavailable:
                    self.assertEqual(value, "")
                elif name == "model":
                    self.assertEqual(value, ref[name])
                else:
                    self.assertAlmostEqual(value, float(ref[name]), places=12, msg=str((row, name)))

    def test_published_quality_and_access(self):
        indices = sweep.bootstrap_indices()
        phase12 = sweep.ROOT / "Phase12/results"
        quality, summary = [], []
        for model in sweep.ORIGINAL:
            for n in sweep.LENGTHS:
                with np.load(sweep.PHASE11D / f"inputs/{model}_{n}.npz") as archive:
                    q = archive["test_quality"]
                    quality.extend(sweep.marginal_rows(model, n, q[:, 0, 0].mean(),
                                                       sweep.article_means(q), indices))
                with np.load(phase12 / f"{model}_{n}.npz") as archive:
                    summary.append(sweep.access_row(model, n, archive["rows"], archive["fields"]))
        self.compare_table(quality, read_csv(sweep.PHASE11D / "results/quality.csv"),
                           {"conditional_med_log10_ccx"})
        self.compare_table(summary, read_csv(phase12 / "model_summary.csv"),
                           {"median_log10_base_CCX", "max_gap_difference"})

    def test_expanded_joint_and_pairing(self):
        # Duplicate Pythia as a test fixture with the four short pairs absent
        # only at 1024. Its joint means should then match Pythia at every N.
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp)
            docs = sweep.anchors()
            keep = np.ones(64, dtype=bool)
            keep[[10, 18, 38, 50]] = False
            for n in sweep.LENGTHS:
                mask = keep.repeat(2) if n == 1024 else np.ones(128, dtype=bool)
                with np.load(sweep.PHASE11D / f"inputs/pythia_{n}.npz") as archive:
                    quality = archive["test_quality"][mask]
                with np.load(sweep.ROOT / f"Phase12/results/pythia_{n}.npz") as archive:
                    rows = np.broadcast_to(archive["rows"][mask, :1, :1], (mask.sum(), 36, 32, 7))
                    np.savez_compressed(results / f"{sweep.MODEL}_{n}.npz", docs=docs[mask],
                                        test_quality=quality, rows=rows, fields=archive["fields"])
            sweep.summarize(results)
            joint = read_csv(results / "joint.csv")
            upper = read_csv(results / "joint_upper.csv")
            self.assertEqual(len(joint), 72)
            self.assertEqual(len(upper), 12)
            self.assertTrue(all(row["docs"] == "60" for row in upper))
            short = read_csv(results / "joint_upper_short.csv")
            self.assertEqual(len(short), 8)
            self.assertEqual({r["N"] for r in short}, {"256", "512"})
            self.assertEqual({r["docs"] for r in short}, {"64"})
            short_full = read_csv(results / "joint_short.csv")
            self.assertEqual(len(short_full), 48)
            marginal = read_csv(results / "quality.csv")
            self.assertEqual([r["docs"] for r in marginal], ["64"] * 6 + ["60"] * 3)
            self.assertEqual(int(marginal[1]["floor_ccx"]),
                             36 * 32 * 435 * sweep.floor(256, 128)["min_loader_ccx"])
            self.assertEqual([int(r["rows"]) for r in read_csv(results / "model_summary.csv")],
                             [128 * 36 * 32, 128 * 36 * 32, 120 * 36 * 32])
            with np.load(sweep.PHASE11D / "inputs/pythia_256.npz") as archive:
                x = archive["test_quality"][keep.repeat(2), 1:3, 1].reshape(60, 4).mean(1)
                self.assertAlmostEqual(float(short_full[0]["mean"]),
                                       archive["test_quality"][:, 1:3, 1].mean())
            self.assertAlmostEqual(float(joint[0]["mean"]), x.mean())
            self.assertAlmostEqual(float(joint[0]["scale"]), x.std(ddof=1) / np.sqrt(60))
            for old, new in zip(upper[:3], upper[-3:], strict=True):
                self.assertEqual(new["model"], sweep.MODEL)
                self.assertEqual(dict(new, model="pythia"), old)
            np.savez(results / f"{sweep.MODEL}_256.npz", docs=docs[::-1])
            with self.assertRaisesRegex(ValueError, "article IDs"):
                sweep.summarize(results)

    def test_invalid_prediction(self):
        with np.load(sweep.PHASE11D / "inputs/opt_256.npz") as archive:
            quality = archive["test_quality"]
        quality[5, 3, 1] = np.nan
        with self.assertRaises(ValueError):
            sweep.article_means(quality)


if __name__ == "__main__":
    unittest.main()
