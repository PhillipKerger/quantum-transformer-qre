"""Compare the generalized schedule with Phase 11D's published ledger."""
import csv
import unittest

if __package__:
    from .floors_qwen import ROOT, floor
else:
    from floors_qwen import ROOT, floor
from Phase11D.src.floors import choices


class FloorTest(unittest.TestCase):
    def test_all_published_width_64_counts_and_ratios(self):
        with (ROOT / "Phase11D/results/floors.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                count = floor(int(row["n"]), 64)
                self.assertEqual(count.pop("head_width"), 64)
                self.assertEqual(count, {k: float(v) for k, v in row.items()})

    def test_width_128_against_eight_independent_tables(self):
        for n in (256, 512, 1024):
            with self.subTest(n=n):
                count = floor(n)
                single = sum(min(choices(w * n, 26, 512))[0]
                             for w in (1, 1, 2, 4, 8, 16, 32, 64))
                self.assertEqual(count["template_min_single"], single)
                self.assertEqual(count["min_loader_ccx"], 17 * (2 * single + 416))
                self.assertEqual(count["classic_vector_ops"], 517 * n - 130)
                self.assertEqual(count["universal_signal_ccx"], 32 * n - 64)
                self.assertGreaterEqual(single, count["universal_signal_ccx"])


if __name__ == "__main__":
    unittest.main()
