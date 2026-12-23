"""Replay the original Phase 11C quality summaries without model weights."""
import csv
from pathlib import Path
import unittest

if __package__:
    from . import policies
else:
    import policies


class PolicyTests(unittest.TestCase):
    def test_published_quality(self):
        root = Path(__file__).resolve().parents[1] / "Phase11C/results"
        with (root / "quality.csv").open(newline="") as f:
            records = list(csv.DictReader(f))
        with (root / "quality_summary.csv").open(newline="") as f:
            summaries = list(csv.DictReader(f))
        self.assertEqual(len(summaries), 6)
        for old in summaries:
            rows = [r for r in records if r["model"] == old["model"] and r["policy"] == old["policy"]]
            replay = policies.summarize(rows)
            self.assertEqual(list(replay), list(old))
            for field, value in replay.items():
                if field in ("model", "policy") or field.startswith("passes_"):
                    self.assertEqual(str(value), old[field])
                else:
                    # Both source tables were rounded to 13 significant digits.
                    self.assertAlmostEqual(value, float(old[field]), delta=1e-11)


if __name__ == "__main__":
    unittest.main()
