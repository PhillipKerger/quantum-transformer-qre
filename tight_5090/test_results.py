"""Regenerate the published tables and check matching against the earlier study."""
import csv
from pathlib import Path
import tempfile
import unittest

if __package__:
    from .diagnostics import summarize, direct
    from .report import HERE, TASKS, aggregate, collect, paired
    from .tables import render
else:
    from diagnostics import summarize, direct
    from report import HERE, TASKS, aggregate, collect, paired
    from tables import render

RESULTS = HERE/"results"


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


class Results(unittest.TestCase):
    def compare(self, filename, records):
        saved = read(RESULTS/filename)
        self.assertEqual(len(saved),len(records))
        for old, new in zip(saved,records,strict=True):
            self.assertEqual(old.keys(),new.keys())
            for key,value in new.items():
                if old[key] != str(value):
                    self.assertAlmostEqual(float(old[key]), float(value),
                                           delta=1e-10*max(1,abs(float(value))))

    def test_summary(self):
        rows, losses, sizes = collect(RESULTS,TASKS)
        summary = aggregate(rows)
        self.compare("metrics.csv", rows)
        self.compare("summary.csv", list(summary.values()))
        self.compare("paired.csv", paired(losses,sizes))
        self.assertEqual(len(rows), 3*3*(13*3*5+9))
        # Verify shared controls with independently archived first-study tables.
        previous = read(HERE.parent/"training_5090/results/summary.csv")
        matched = 0
        for row in previous:
            mode = row["trained"]
            if row["task"] not in TASKS or mode not in ("standard","mean","guo") or row["inference"]!=mode:
                continue
            new = summary[row["task"],mode,"trained",int(row["n"])]
            for key in ("accuracy","nll"):
                self.assertAlmostEqual(float(row[key]),new[key],delta=1e-6)
            matched += 1
        self.assertEqual(matched,48)
        with tempfile.TemporaryDirectory() as folder:
            render(RESULTS,Path(folder))
            for stem in ("retrieval","language"):
                path = stem+".tex"
                self.assertEqual((Path(folder)/path).read_text(),(RESULTS/path).read_text())

    def test_audit(self):
        self.compare("direct_summary.csv", direct(RESULTS))
        data = summarize(RESULTS,TASKS)
        for name, records in zip(("runs","precision","diagnostics","resources"),data,strict=True):
            self.compare(name+".csv",records)
        runs, checks, diag, costs = data
        self.assertEqual(len(runs),144)
        self.assertEqual(len({row["final_sha256"] for row in runs}),len(runs))
        self.assertEqual(sum(not row["reused_control"] for row in runs),108)
        self.assertEqual(len(checks),12)
        for check in checks:
            self.assertEqual(check["input2_count"],3*256*(10 if check["task"]=="lm" else 3))
            self.assertGreater(check["input2_min"],-1e-4)
            self.assertGreater(check["weight2_min"],-1e-4)
        self.assertEqual(len(diag),44)
        self.assertEqual(len(costs),len(diag))
        for row in costs:
            self.assertEqual(row["rows"],3840 if row["task"]=="lm" else 576)
            if row["trained"] in ("guo","FS","SF","SS"):
                self.assertEqual(row["beta_median"],1.)


if __name__ == "__main__":
    unittest.main()
