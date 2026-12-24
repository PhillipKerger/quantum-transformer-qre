"""Audit the boundary grid and reproduce its tables using NumPy alone."""
import argparse
import csv
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import design as d
else:
    import design as d


GROUPS = ("controls", *d.GROUPS)
TASKS = (*d.TASKS, "lm")
MODES = ("exact", "taylor", "mean")
FIELDS = ("nll", "correct", "tv", "changed")
PROBE = ("score_norm", "pmax", "tv_uniform", "score_min", "gain", "value_rms", "mix_rms", "post_gain_rms")
NOISE = (1e-10, 1e-8, 1e-6, 1e-4, 1e-2)
REPEATS = 4
TABLES = ("runs", "runtime", "learning", "metrics", "summary", "paired", "swaps",
          "precision_seeds", "precision", "perturbation_seeds", "perturbations", "diagnostics")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def source_digest():
    return sha256("".join((d.HERE / name).read_text(encoding="utf8")
                          for name in ("assess.py", "laws.py", "design.py")).encode()).hexdigest()


@lru_cache(None)
def corpus():
    return json.loads((d.ROOT / "training_5090" / "corpus.json").read_text())["splits"]


def test_sizes():
    data = corpus()["test"]
    sizes = np.diff(data["starts"] + [data["tokens"]])
    require(len(sizes) == 60 and sizes.sum() == 322009 and (sizes > 0).all(), "test split")
    return sizes


@lru_cache(None)
def order_digest(seed):
    # Recreate train.blocks on CPU from the token count alone.
    population = (corpus()["train"]["tokens"] - 1) // 256
    order = np.random.default_rng(43).permutation(population)[:6144*64]
    np.random.default_rng(seed).shuffle(order)
    return sha256(order.astype("<i8").tobytes()).hexdigest()


def parameters(job):
    task, shape, rule, _ = job
    depth, width, heads = d.SHAPES.get(shape, (3, 128, 4))
    vocab = 8192 if task == "lm" else 512
    classes = 8192 if task == "lm" else 8 if task == "count" else 16
    return (vocab + classes + 2)*width + depth*(12*width**2 + 4*width + heads*(rule in d.ESCAPE))


def audit_training(job, seed, run, starts):
    task, shape, rule, amp = job
    control = job in d.controls()
    mode = ("guo" if rule == "FF" else rule) if control else d.key(job)
    require((run["task"], run["mode"], run["seed"]) == (task, mode, seed), "training identity")
    require(run.get("amp", True if control else None) == amp, "training precision")
    require(run["parameters"] == parameters(job), "parameter count")
    base = run["init_sha256"] if control else run["base_sha256"]
    for h in (base, run["init_sha256"], run["final_sha256"]):
        require(len(h) == 64 and all(c in "0123456789abcdef" for c in h), "invalid digest")
    require((base == run["init_sha256"]) == (rule not in d.ESCAPE), "gain parameter digest")
    require(run["init_sha256"] != run["final_sha256"], "unchanged checkpoint")
    # Alignment changes K, so initializations match within each task and shape.
    require(base == starts.setdefault((task, shape, seed), base), "unmatched base initialization")
    if task == "lm":
        require(run["order_sha256"] == order_digest(seed), "unmatched LM order")
    plan = [[6144, 64, 256]] if task == "lm" else [[768, 64, 64], [640, 64, 128], [128, 64, 256]]
    require(run["plan"] == plan, "training plan")
    step = tokens = index = 0
    seconds = 0.
    interval = 512 if task == "lm" else 128
    require(len(run["history"]) == sum(u for u, _, _ in plan)//interval, "incomplete history")
    for updates, batch, n in plan:
        for _ in range(updates // interval):
            step += interval
            tokens += interval * batch * n
            r = run["history"][index]
            index += 1
            require((r["step"], r["tokens"], r["n"]) == (step, tokens, n), "training history")
            require(np.isfinite(list(r.values())).all() and seconds <= r["seconds"] and r["loss"] >= 0
                    and r["lr"] > 0 and 0 <= r["grad_norm"] <= r["max_grad_norm"], "invalid trace")
            seconds = r["seconds"]
    require(len(run["history"]) == index and run["steps"] == step and run["tokens"] == tokens
            and 0 < seconds <= run["train_seconds"], "incomplete training")
    return base


def prediction(values, ref, targets):
    """Convert per-target means to rates, retaining integer top-1 changes."""
    loss, accuracy, tv, changed = values
    count = round(changed*targets)
    require(0 <= accuracy <= 1 and 0 <= tv <= 1.000001 and 0 <= changed <= 1 and loss >= 0
            and abs(count-changed*targets) < 1e-6, "invalid prediction rates")
    return dict(nll=loss, accuracy=accuracy, delta_nll=loss-ref[0], delta_accuracy=accuracy-ref[1],
                tv=tv, targets=targets, flips=count, flip_pct=100*count/targets)


def scores(f, job, n):
    task, _, rule, _ = job
    sizes = f[f"sizes_{n}"]
    values = f[f"scores_{n}"]
    expected = test_sizes() if task == "lm" else np.ones(2048)
    require(np.array_equal(sizes, expected), f"held-out sizes at {n}")
    require(values.shape == (len(MODES), len(sizes), len(FIELDS)) and np.isfinite(values).all()
            and (values >= 0).all() and (values[:, :, 1:] <= sizes[:, None]*1.000001).all(),
            f"invalid score totals at {n}")
    counts = values[:, :, [1, 3]]
    require((counts == np.floor(counts)).all() and (values[0, :, 2:] == 0).all(), "invalid paired scores")
    if rule == "mean":
        require((values == values[:1]).all(), "mean identity")
    targets = int(sizes.sum())
    means = values.sum(axis=1)/targets
    rows = [dict(n=n, inference=name, **prediction(v, means[0], targets)) for name, v in zip(MODES, means)]
    return rows, values


def stress(f, job):
    task, _, rule, _ = job
    labels = ["fp64", "taylor64", "fp32", "taylor32_vs_taylor64", "amp"]
    if rule in d.ESCAPE:
        labels += ["naive", "naive_amp"]
    noisy = (task == "aligned" and rule != "mean") or (task == "lm" and rule == "SSgain")
    draws = {level: [f"noise_{level:g}_{i}" for i in range(REPEATS)] for level in NOISE} if noisy else {}
    names = labels + [name for group in draws.values() for name in group]
    a = f["stress"]
    require(f["checks"].tolist() == names and a.shape == (len(names), 4)
            and np.isfinite(a).all() and (a[0, 2:] == 0).all(), "precision checks")
    data = dict(zip(names, a))
    targets = 512 if task == "lm" else 128
    precision, noise = [], []
    for label in labels:
        ref = "taylor64" if label == "taylor32_vs_taylor64" else "fp64"
        precision.append(dict(n=256, method=label, reference=ref, **prediction(data[label], data[ref], targets)))
    # The four draws are nested in each training seed and paired over noise levels.
    for level, group in draws.items():
        avg = np.mean([data[k] for k in group], axis=0)
        noise.append(dict(n=256, noise=level, repeats=REPEATS, reference="fp32",
                          **prediction(avg, data["fp32"], targets*REPEATS)))
    return precision, noise


def diagnostics(f, job, n):
    task, shape, rule, _ = job
    a = f[f"probe_{n}"]
    if rule == "mean":
        require(a.size == 0, "unexpected mean probe")
        return None
    depth, _, heads = d.SHAPES.get(shape, (3, 128, 4))
    batch = 16 if task == "lm" else min(256, 65536//n)
    require(a.shape == (depth, batch, heads, len(PROBE)) and np.isfinite(a).all(), "probe dimensions")
    values = dict(zip(PROBE, a.reshape(-1, len(PROBE)).T))
    base = rule.removesuffix("center").removesuffix("gain").removesuffix("diff")
    if base != "standard":
        require(values["score_norm"].max() <= d.RADII.get(base, 1)*1.0001, "score bound")
    require((values["gain"] > 0).all() and (values["pmax"] <= 1).all()
            and np.allclose(values["mix_rms"]*values["gain"], values["post_gain_rms"]), "invalid probe")
    result = {k: v.mean() for k, v in values.items()}
    result.update(n=n, probe_rows=len(a.reshape(-1, len(PROBE))),
                  negative_linear=(values["score_min"] < -1).mean(),
                  guarded=(values["score_min"] < -.999).mean() if base == "standard" or d.RADII.get(base, 0) > 1 else 0.,
                  max_score_norm=values["score_norm"].max(), max_pmax=values["pmax"].max())
    return result


def read_fit(path, job, seed, starts, source):
    lm = job[0] == "lm"
    lengths = (256,) if lm else d.LENGTHS
    with np.load(path, allow_pickle=False) as f:
        run = json.loads(str(f["run"]))
        base = audit_training(job, seed, run, starts)
        require(str(f["source"]) == source, "evaluation source digest")
        require(tuple(f["fields"]) == FIELDS and tuple(f["modes"]) == MODES
                and tuple(f["diagnostics"]) == PROBE and tuple(f["lengths"]) == lengths, "archive schema")
        metadata = {k: run[k] for k in ("steps", "tokens", "gpu", "torch", "cuda", "init_sha256",
                                        "final_sha256", "train_seconds")}
        metadata.update(base_sha256=base, order_sha256=run.get("order_sha256", ""),
                        source_sha256=source, archive_sha256=sha256(path.read_bytes()).hexdigest(),
                        file=path.name, train_peak_gib=run["peak_gib"], eval_seconds=float(f["eval_seconds"]),
                        eval_peak_gib=float(f["peak_gib"]))
        for k in ("train_seconds", "eval_seconds", "train_peak_gib", "eval_peak_gib"):
            require(np.isfinite(metadata[k]) and metadata[k] > 0, f"invalid {k}")
        precision, noise = stress(f, job)
        rows, probes = [], []
        for n in lengths:
            scores_n, article_totals = scores(f, job, n)
            rows.extend(scores_n)
            probe = diagnostics(f, job, n)
            if probe is not None:
                probes.append(probe)
    return (dict(runs=[metadata], learning=run["history"], metrics=rows, diagnostics=probes,
                 precision_seeds=precision, perturbation_seeds=noise), article_totals if lm else None)


def average(rows, keys):
    """Equal seed weight, ranges over seed means, pooled counts across fits."""
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    out = []
    for key, by_seed in groups.items():
        require(tuple(row["seed"] for row in by_seed) == d.SEEDS, "incomplete or duplicated seeds")
        entry = dict(zip(keys, key), seeds=len(by_seed))
        for k in by_seed[0]:
            if k in entry or k == "seed":
                continue
            values = [r[k] for r in by_seed]
            if k in ("targets", "flips", "probe_rows"):
                entry[k] = sum(values)
            elif k in ("max_score_norm", "max_pmax"):
                entry[k] = max(values)
            else:
                entry[k] = np.mean(values)
                entry[k + "_min"] = min(values)
                entry[k + "_max"] = max(values)
        out.append(entry)
    return out


def intervals(articles):
    """Shared article draws for all contrasts, conditional on the three fitted seeds."""
    if not articles:
        return [], []
    sizes = test_sizes()
    draws = np.random.default_rng(1704).integers(len(sizes), size=(10000, len(sizes)))
    freq = np.stack([np.bincount(row, minlength=len(sizes)) for row in draws]).astype(float)
    totals = freq @ sizes

    def interval(diff):
        per_seed = diff.sum(1) / sizes.sum()
        samples = (freq @ diff.mean(0)) / totals
        lo, hi = np.quantile(samples, [.025, .975])
        return dict(estimate=per_seed.mean(), lo=lo, hi=hi,
                    **{f"seed_{seed}": v for seed, v in zip(d.SEEDS, per_seed)})

    gaps, swaps = [], []
    for (shape, rule), by_seed in articles.items():
        require(tuple(by_seed) == d.SEEDS, "missing LM fits")
        data = np.stack(list(by_seed.values()))
        for ref in ("standard", "FF"):
            if ref == rule:
                continue
            other = np.stack([articles[shape, ref][s] for s in d.SEEDS])
            gaps.append(dict(shape=shape, rule=rule, reference=ref,
                             **interval(data[:, 0, :, 0] - other[:, 0, :, 0])))
        for i, label in enumerate(MODES[1:], 1):
            for j, metric in enumerate(("delta_nll", "delta_accuracy", "tv", "flip_pct")):
                diff = data[:, i, :, j] - data[:, 0, :, j]
                swaps.append(dict(shape=shape, rule=rule, inference=label, metric=metric,
                                  **interval(diff*100 if j == 3 else diff)))
    return gaps, swaps


def selected(groups, tasks):
    # Language-only reporting still needs the two same-size anchor fits.
    for group in GROUPS:
        for job in d.controls() if group == "controls" else d.jobs(group):
            anchor = (group == "controls" and job[0] == "lm" and job[2] in ("FF", "standard")
                      and "language" in groups)
            if job[0] in tasks and (group in groups or anchor):
                yield group, job


def tabulate(raw, work):
    source, starts, articles = source_digest(), {}, {}
    tables = {name: [] for name in TABLES}
    keys = ("group", "task", "shape", "rule", "amp", "parameters")
    for group, job in work:
        task, shape, rule, amp = job
        common = dict(zip(keys, (group, task, shape, rule, amp, parameters(job))))
        local = {name: [] for name in ("runs", "learning", "metrics", "diagnostics",
                                        "precision_seeds", "perturbation_seeds")}
        for seed in d.SEEDS:
            path = raw / (d.identifier(job, seed) + ".npz")
            try:
                rows, totals = read_fit(path, job, seed, starts, source)
            except (KeyError, ValueError, IndexError) as error:
                raise ValueError(f"{path.name} — {error}") from error
            if totals is not None:
                articles.setdefault((shape, rule), {})[seed] = totals
            for name, values in rows.items():
                local[name].extend(dict(**common, seed=seed, **v) for v in values)
        require(len({r["base_sha256"] for r in local["runs"]}) == len(d.SEEDS), "repeated seed initialization")
        for name in ("runs", "metrics", "precision_seeds", "perturbation_seeds"):
            tables[name].extend(local[name])
        for target, name, extra in (
            ("learning", "learning", ("step", "tokens", "n", "lr")),
            ("diagnostics", "diagnostics", ("n",)),
            ("precision", "precision_seeds", ("n", "method", "reference")),
            ("perturbations", "perturbation_seeds", ("n", "noise", "repeats", "reference")),
            ("summary", "metrics", ("n", "inference")),
        ):
            aggregate = average(local[name], keys + extra)
            if target == "summary":
                for r in aggregate:
                    r["perplexity"] = np.exp(r["nll"]) if task == "lm" else ""
            tables[target].extend(aggregate)
        runtime = dict(**common, fits=len(d.SEEDS), reused=group == "controls")
        for k in ("train_seconds", "eval_seconds", "train_peak_gib", "eval_peak_gib"):
            values = [r[k] for r in local["runs"]]
            runtime.update({k: np.mean(values), k + "_min": min(values), k + "_max": max(values)})
            if k.endswith("seconds"):
                runtime[k + "_total"] = sum(values)
        tables["runtime"].append(runtime)
    require(tables["runs"], "no matching jobs")
    tables["paired"], tables["swaps"] = intervals(articles)
    return tables


def latex(folder, tables):
    def write(name, columns, heading, rows):
        if rows:
            lines = [r"\begin{tabular}{" + columns + "}", r"\toprule", heading + r" \\",
                     r"\midrule", *[r" & ".join(row) + r" \\" for row in rows],
                     r"\bottomrule", r"\end{tabular}"]
            (folder / name).write_text("\n".join(lines) + "\n", encoding="utf8")

    lookup = {(r["task"], r["shape"], r["rule"], r["amp"], r["inference"]): r
              for r in tables["summary"] if r["n"] == 256}
    gaps = {(r["shape"], r["rule"]): r for r in tables["paired"] if r["reference"] == "standard"}
    synthetic, lm = {}, []
    for (task, shape, rule, amp, mode), r in lookup.items():
        if mode != "exact":
            continue
        t = lookup[task, shape, rule, amp, "taylor"]
        if task == "lm":
            gap = gaps.get((shape, rule))
            delta = (f"{gap['estimate']:.4f} [{gap['lo']:.4f}, {gap['hi']:.4f}]" if gap else "---")
            lm.append([shape, rule, f"{r['parameters']/1e6:.2f}", f"{r['nll']:.5f}",
                       f"{r['perplexity']:.2f}", delta, f"{t['tv']:.3g}"])
        else:
            row = synthetic.setdefault((rule, amp), [rule, "BF16" if amp else "FP32"] + ["---"]*6)
            offset = 2 + 2*d.TASKS.index(task)
            row[offset:offset+2] = [f"{100*r['accuracy']:.2f}", f"{100*t['accuracy']:.2f}"]
    write("retrieval.tex", "llrrrrrr",
          r"Rule & Train & \multicolumn{2}{c}{Paired} & \multicolumn{2}{c}{Aligned}"
          r" & \multicolumn{2}{c}{Count} \\"
          "\n" + r" & & Acc.\ (\%) & Taylor & Acc.\ (\%) & Taylor & Acc.\ (\%) & Taylor",
          list(synthetic.values()))
    write("language.tex", "llrrrrr",
          r"Shape & Rule & Params (M) & NLL & PPL & $\Delta$ vs standard [95\% CI] & Taylor TV",
          sorted(lm, key=lambda row: row[0]))


def export(folder, tables):
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        if rows:
            with (folder / f"{name}.csv").open("w", encoding="utf8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
    latex(folder, tables)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=d.RESULTS)
    parser.add_argument("--output", type=Path, help="Use a separate folder for partial reports")
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    args = parser.parse_args()
    tables = tabulate(args.results / "raw", selected(args.groups, args.tasks))
    folder = args.output or args.results
    export(folder, tables)
    print(f"Audited {len(tables['runs'])} fits. Wrote {len(tables['summary'])} summaries to {folder}.")


if __name__ == "__main__":
    main()
