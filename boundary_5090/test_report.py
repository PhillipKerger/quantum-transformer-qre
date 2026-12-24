"""Small CPU-only fixtures for paired scoring, run audits and uncertainty."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

if __package__:
    from . import report as r
else:
    import report as r

d = r.d


def digest(text):
    return sha256(str(text).encode()).hexdigest()


def training(job, seed):
    task, shape, rule, amp = job
    lm = task == "lm"
    mode = ("guo" if rule == "FF" else rule) if job in d.controls() else d.key(job)
    plan = [[6144, 64, 256]] if lm else [[768, 64, 64], [640, 64, 128], [128, 64, 256]]
    history = []
    step = tokens = 0
    stride = 512 if lm else 128
    for updates, batch, n in plan:
        for _ in range(updates // stride):
            step += stride
            tokens += batch * n * stride
            history.append(dict(step=step, tokens=tokens, n=n, lr=.0001, loss=3,
                                grad_norm=1, max_grad_norm=2, seconds=step/100))
    base = digest((task, shape, seed))
    run = dict(task=task, mode=mode, seed=seed, plan=plan, history=history, steps=step,
               tokens=tokens, parameters=r.parameters(job), train_seconds=70, peak_gib=2,
               gpu="fixture", cuda="fixture", torch="fixture", final_sha256=digest((rule, seed)),
               init_sha256=digest((base, "gain")) if rule in d.ESCAPE else base)
    if job not in d.controls():
        run.update(amp=amp, base_sha256=base)
    if lm:
        run["order_sha256"] = r.order_digest(seed)
    return run


def fixture(job, seed):
    task, shape, rule, _ = job
    lm = task == "lm"
    depth, _, heads = d.SHAPES.get(shape, (3, 128, 4))
    lengths = (256,) if lm else d.LENGTHS
    checks = ["fp64", "taylor64", "fp32", "taylor32_vs_taylor64", "amp"]
    if rule in d.ESCAPE:
        checks.extend(("naive", "naive_amp"))
    if (task == "aligned" and rule != "mean") or (lm and rule == "SSgain"):
        checks.extend(f"noise_{n:g}_{i}" for n in r.NOISE for i in range(4))
    stress = np.zeros((len(checks), 4))
    stress[:, 0] = 3
    stress[1, 0] = 3.5
    stress[3, 0] = 3.51
    for i, name in enumerate(checks):
        if name.startswith("noise"):
            stress[i, 2:] = int(name[-1])/128
    data = dict(run=json.dumps(training(job, seed)), modes=r.MODES, fields=r.FIELDS, diagnostics=r.PROBE,
                source=r.source_digest(), lengths=lengths, checks=checks, stress=stress,
                peak_gib=2., eval_seconds=1.)
    for n in lengths:
        sizes = r.test_sizes() if lm else np.ones(2048, dtype=int)
        totals = np.zeros((3, len(sizes), 4))
        loss = 3 + (seed - 1701)*.1 + .25*(rule == "FF")
        totals[:, :, 0] = (loss + np.array([[0], [.02], [.1]]))*sizes
        totals[0, :, 1] = seed - 1701 > 0
        totals[1, :, 2] = sizes/32
        totals[1, 0, 3] = 1
        batch = 16 if lm else min(256, 65536//n)
        probe = np.zeros((depth, batch, heads, 8))
        probe[..., 4] = 1
        probe[..., 1] = 1/n
        if rule == "mean":
            probe = np.empty(0)
            totals[:] = totals[0]
        data.update({f"sizes_{n}": sizes, f"scores_{n}": totals, f"probe_{n}": probe})
    return data


class ReportTests(unittest.TestCase):
    def test_complete(self):
        work = [("controls", ("lm", d.BASE, k, True)) for k in ("FF", "standard")]
        work.append(("precision", ("aligned", "small", "SSgain", False)))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for _, job in work:
                for seed in d.SEEDS:
                    np.savez_compressed(folder/d.identifier(job, seed), **fixture(job, seed))
            tables = r.tabulate(folder, work)
            r.export(folder, tables)
            for table in r.TABLES:
                self.assertTrue((folder/f"{table}.csv").is_file())
            self.assertTrue((folder/"language.tex").is_file())
            self.assertEqual(len(tables["runs"]), 9)
            self.assertEqual(len(tables["learning"]), 36)
            self.assertEqual(len(tables["summary"]), 21)
            exact = next(x for x in tables["summary"] if x["task"] == "aligned" and x["inference"] == "exact")
            self.assertAlmostEqual(exact["accuracy"], 2/3)
            self.assertEqual((exact["accuracy_min"], exact["accuracy_max"]), (0., 1.))
            t = next(x for x in tables["summary"] if x["task"] == "lm" and x["inference"] == "taylor")
            self.assertEqual((t["targets"], t["flips"]), (966027, 3))
            self.assertAlmostEqual(t["tv"], 1/32)
            self.assertAlmostEqual(t["delta_nll"], .02)
            for k in ("estimate", "lo", "hi"):
                self.assertAlmostEqual(tables["paired"][0][k], .25)
                self.assertAlmostEqual(tables["paired"][1][k], -.25)
                self.assertAlmostEqual(tables["swaps"][0][k], .02)
            p = next(x for x in tables["precision"] if x["method"] == "taylor32_vs_taylor64")
            self.assertAlmostEqual(p["delta_nll"], .01)
            noise = tables["perturbations"][0]
            self.assertEqual((noise["targets"], noise["flips"]), (3*4*128, 18))
            self.assertAlmostEqual(noise["tv"], 1.5/128)

    def test_article_weighted_and_paired(self):
        sizes = r.test_sizes()
        train = np.zeros((3, len(sizes), 4))
        fits = {(d.BASE, k): {} for k in ("FF", "standard")}
        for i, seed in enumerate(d.SEEDS):
            x = train.copy()
            x[0, :, 0] = sizes*(1+np.arange(len(sizes)) % 2 + i)
            fits[d.BASE, "FF"][seed] = x
            fits[d.BASE, "standard"][seed] = train
        gaps, _ = r.intervals(fits)
        rng = np.random.default_rng(1704)
        draws = rng.integers(len(sizes), size=(10000, len(sizes)))
        delta = sizes*(2 + np.arange(len(sizes)) % 2)
        bootstrap = delta[draws].sum(1) / sizes[draws].sum(1)
        self.assertAlmostEqual(gaps[0]["estimate"], delta.sum()/sizes.sum())
        self.assertAlmostEqual(gaps[0]["lo"], np.quantile(bootstrap, .025))
        self.assertAlmostEqual(gaps[0]["lo"], -gaps[1]["hi"])

    def test_reject_inconsistent_records(self):
        job = ("lm", d.BASE, "FF", True)
        seed = d.SEEDS[0]
        run = training(job, seed)
        for changes in (dict(order_sha256="0"*64), dict(history=run["history"][:-1]),
                        dict(steps=1), dict(amp=False), dict(parameters=1)):
            with self.assertRaises(ValueError):
                r.audit_training(job, seed, {**run, **changes}, {})
        with self.assertRaisesRegex(ValueError, "initialization"):
            r.audit_training(job, seed, run, {("lm", d.BASE, seed): digest("other")})
        f = fixture(job, seed)
        f["scores_256"][0, 0, 2] = 1
        with self.assertRaisesRegex(ValueError, "paired"):
            r.scores(f, job, 256)
        f["sizes_256"][0] -= 1
        with self.assertRaisesRegex(ValueError, "sizes"):
            r.scores(f, job, 256)
        f["probe_256"][0, 0, 0, 0] = 1.1
        with self.assertRaisesRegex(ValueError, "score bound"):
            r.diagnostics(f, job, 256)


if __name__ == "__main__":
    unittest.main()
